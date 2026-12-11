//! async_io part + file IO of the runner template (A4).
//!
//! - safetensors read/write (binary, 8-byte aligned header so data starts aligned), JSON (minimal
//!   parser/writer, no dependency), atomic writes (tmp file, fsync, rename).
//! - File-access log: every file the runner opens goes through [`read_file`]; in verify mode reads
//!   outside the verify input dir are refused (the binary never reads truth) and every path is
//!   logged so tests can prove it.
//! - [`AsyncLog`]: device metrics -> one async D2H per cadence step into a pinned ring slot (one
//!   event per slot), drained by one background thread (blocks on a channel, never spins), host
//!   formatting off the step thread; ring full -> drop and count, never grow.
//! - [`AsyncCkpt`]: snapshot arena ranges (params, optimizer state, step counters, sim state) to
//!   a pinned staging buffer with async D2H, background thread writes safetensors atomically and
//!   keeps the last N; [`load_ckpt`] restores before graph capture.
use crate::stream::{Ctx, Event, Pinned, Stream};
use crate::types::*;
use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::sync::mpsc;
use std::sync::{Arc, Mutex};

// ------------------------------------------------------------------ access log / guarded reads

static ACCESS: Mutex<Vec<PathBuf>> = Mutex::new(Vec::new());
static ALLOWED_ROOT: Mutex<Option<PathBuf>> = Mutex::new(None);

/// Restrict reads to `root` (verify mode). `None` lifts the restriction.
pub fn restrict_reads(root: Option<&Path>) {
    *ALLOWED_ROOT.lock().unwrap() = root.map(|r| std::fs::canonicalize(r).unwrap_or_else(|_| r.to_path_buf()));
}
/// Every path read through [`read_file`] in this process.
pub fn access_log() -> Vec<PathBuf> {
    ACCESS.lock().unwrap().clone()
}
pub fn clear_access_log() {
    ACCESS.lock().unwrap().clear();
}
/// Read a whole file (logged; refused outside the allowed root in verify mode).
pub fn read_file(p: &Path) -> Res<Vec<u8>> {
    let canon = std::fs::canonicalize(p).unwrap_or_else(|_| p.to_path_buf());
    ACCESS.lock().unwrap().push(canon.clone());
    if let Some(root) = ALLOWED_ROOT.lock().unwrap().as_ref() {
        if !canon.starts_with(root) {
            crate::fta_bail!("verify mode: refusing to read {} (outside {}; the binary reads only staged inputs)", p.display(), root.display());
        }
    }
    std::fs::read(p).map_err(|e| Error(format!("{}: {e}", p.display())))
}

/// Write via tmp + fsync + rename (readers never see a partial file).
pub fn write_atomic(p: &Path, bytes: &[u8]) -> Res<()> {
    use std::io::Write;
    if let Some(d) = p.parent() {
        std::fs::create_dir_all(d)?;
    }
    let tmp = p.with_extension(format!("tmp{}", std::process::id()));
    {
        let mut f = std::fs::File::create(&tmp)?;
        f.write_all(bytes)?;
        f.sync_all()?;
    }
    std::fs::rename(&tmp, p).map_err(|e| Error(format!("rename {}: {e}", p.display())))
}

// ------------------------------------------------------------------ JSON (minimal)

#[derive(Clone, Debug, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(BTreeMap<String, Json>),
}
impl Json {
    pub fn get(&self, k: &str) -> Option<&Json> {
        match self {
            Json::Obj(m) => m.get(k),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Json::Str(s) => Some(s),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Json::Num(n) => Some(*n),
            _ => None,
        }
    }
    pub fn as_arr(&self) -> &[Json] {
        match self {
            Json::Arr(a) => a,
            _ => &[],
        }
    }
    pub fn str_list(&self) -> Vec<String> {
        self.as_arr().iter().filter_map(|x| x.as_str().map(String::from)).collect()
    }
    pub fn parse(s: &str) -> Res<Json> {
        let b = s.as_bytes();
        let mut i = 0;
        let v = parse_v(b, &mut i)?;
        ws(b, &mut i);
        if i != b.len() {
            crate::fta_bail!("json: trailing data at {i}");
        }
        Ok(v)
    }
    pub fn dump(&self) -> String {
        match self {
            Json::Null => "null".into(),
            Json::Bool(b) => b.to_string(),
            Json::Num(n) => {
                if n.fract() == 0.0 && n.abs() < 1e15 {
                    format!("{}", *n as i64)
                } else {
                    format!("{n}")
                }
            }
            Json::Str(s) => esc(s),
            Json::Arr(a) => format!("[{}]", a.iter().map(|x| x.dump()).collect::<Vec<_>>().join(",")),
            Json::Obj(m) => format!("{{{}}}", m.iter().map(|(k, v)| format!("{}:{}", esc(k), v.dump())).collect::<Vec<_>>().join(",")),
        }
    }
}
fn esc(s: &str) -> String {
    let mut o = String::from("\"");
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            '\n' => o.push_str("\\n"),
            '\r' => o.push_str("\\r"),
            '\t' => o.push_str("\\t"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o.push('"');
    o
}
fn ws(b: &[u8], i: &mut usize) {
    while *i < b.len() && b[*i].is_ascii_whitespace() {
        *i += 1;
    }
}
fn parse_v(b: &[u8], i: &mut usize) -> Res<Json> {
    ws(b, i);
    let Some(&c) = b.get(*i) else { crate::fta_bail!("json: unexpected end") };
    match c {
        b'{' => {
            *i += 1;
            let mut m = BTreeMap::new();
            ws(b, i);
            if b.get(*i) == Some(&b'}') {
                *i += 1;
                return Ok(Json::Obj(m));
            }
            loop {
                ws(b, i);
                let k = match parse_v(b, i)? {
                    Json::Str(s) => s,
                    _ => crate::fta_bail!("json: object key at {i} is not a string"),
                };
                ws(b, i);
                if b.get(*i) != Some(&b':') {
                    crate::fta_bail!("json: expected ':' at {i}");
                }
                *i += 1;
                m.insert(k, parse_v(b, i)?);
                ws(b, i);
                match b.get(*i) {
                    Some(b',') => *i += 1,
                    Some(b'}') => {
                        *i += 1;
                        return Ok(Json::Obj(m));
                    }
                    _ => crate::fta_bail!("json: expected ',' or '}}' at {i}"),
                }
            }
        }
        b'[' => {
            *i += 1;
            let mut a = vec![];
            ws(b, i);
            if b.get(*i) == Some(&b']') {
                *i += 1;
                return Ok(Json::Arr(a));
            }
            loop {
                a.push(parse_v(b, i)?);
                ws(b, i);
                match b.get(*i) {
                    Some(b',') => *i += 1,
                    Some(b']') => {
                        *i += 1;
                        return Ok(Json::Arr(a));
                    }
                    _ => crate::fta_bail!("json: expected ',' or ']' at {i}"),
                }
            }
        }
        b'"' => {
            *i += 1;
            let mut s = Vec::new();
            while *i < b.len() && b[*i] != b'"' {
                if b[*i] == b'\\' {
                    *i += 1;
                    match b.get(*i) {
                        Some(b'n') => s.push(b'\n'),
                        Some(b't') => s.push(b'\t'),
                        Some(b'r') => s.push(b'\r'),
                        Some(b'b') => s.push(8),
                        Some(b'f') => s.push(12),
                        Some(b'u') => {
                            let h = std::str::from_utf8(&b[*i + 1..*i + 5]).map_err(|_| Error("json: bad \\u".into()))?;
                            let cp = u32::from_str_radix(h, 16).map_err(|_| Error("json: bad \\u".into()))?;
                            let mut buf = [0u8; 4];
                            s.extend_from_slice(char::from_u32(cp).unwrap_or('?').encode_utf8(&mut buf).as_bytes());
                            *i += 4;
                        }
                        Some(&c) => s.push(c),
                        None => crate::fta_bail!("json: bad escape"),
                    }
                } else {
                    s.push(b[*i]);
                }
                *i += 1;
            }
            *i += 1;
            Ok(Json::Str(String::from_utf8_lossy(&s).into_owned()))
        }
        b't' if b[*i..].starts_with(b"true") => {
            *i += 4;
            Ok(Json::Bool(true))
        }
        b'f' if b[*i..].starts_with(b"false") => {
            *i += 5;
            Ok(Json::Bool(false))
        }
        b'n' if b[*i..].starts_with(b"null") => {
            *i += 4;
            Ok(Json::Null)
        }
        _ => {
            let st = *i;
            while *i < b.len() && matches!(b[*i], b'-' | b'+' | b'.' | b'e' | b'E' | b'0'..=b'9') {
                *i += 1;
            }
            let t = std::str::from_utf8(&b[st..*i]).unwrap_or("");
            t.parse::<f64>().map(Json::Num).map_err(|_| Error(format!("json: bad value at {st}")))
        }
    }
}

// ------------------------------------------------------------------ safetensors

#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub dtype: DType,
    pub shape: Vec<usize>,
    pub data: Vec<u8>,
}
impl Tensor {
    pub fn from_slice<T: Pod>(shape: Vec<usize>, v: &[T]) -> Tensor {
        Tensor { dtype: T::DTYPE, shape, data: as_bytes(v).to_vec() }
    }
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
    /// Values as f64 (any dtype).
    pub fn f64s(&self) -> Vec<f64> {
        let w = self.dtype.size();
        self.data
            .chunks_exact(w)
            .map(|c| match self.dtype {
                DType::F64 => f64::from_le_bytes(c.try_into().unwrap()),
                DType::F32 => f32::from_le_bytes(c.try_into().unwrap()) as f64,
                DType::BF16 => bf16(u16::from_le_bytes(c.try_into().unwrap())).to_f32() as f64,
                DType::F16 => half_to_f64(u16::from_le_bytes(c.try_into().unwrap())),
                DType::I64 => i64::from_le_bytes(c.try_into().unwrap()) as f64,
                DType::I32 => i32::from_le_bytes(c.try_into().unwrap()) as f64,
                DType::U32 => u32::from_le_bytes(c.try_into().unwrap()) as f64,
                DType::U64 => u64::from_le_bytes(c.try_into().unwrap()) as f64,
                DType::I16 => i16::from_le_bytes(c.try_into().unwrap()) as f64,
                DType::U16 => u16::from_le_bytes(c.try_into().unwrap()) as f64,
                DType::I8 => c[0] as i8 as f64,
                DType::U8 | DType::Bool => c[0] as f64,
            })
            .collect()
    }
}
fn half_to_f64(h: u16) -> f64 {
    let s = if h >> 15 == 1 { -1.0 } else { 1.0 };
    let e = ((h >> 10) & 31) as i32;
    let m = (h & 1023) as f64;
    match e {
        0 => s * m * 2f64.powi(-24),
        31 => {
            if m == 0.0 {
                s * f64::INFINITY
            } else {
                f64::NAN
            }
        }
        _ => s * (1.0 + m / 1024.0) * 2f64.powi(e - 15),
    }
}

pub type Tensors = BTreeMap<String, Tensor>;

pub fn st_parse(b: &[u8]) -> Res<(Tensors, BTreeMap<String, String>)> {
    if b.len() < 8 {
        crate::fta_bail!("safetensors: too short");
    }
    let n = u64::from_le_bytes(b[..8].try_into().unwrap()) as usize;
    if 8 + n > b.len() {
        crate::fta_bail!("safetensors: header longer than file");
    }
    let h = Json::parse(std::str::from_utf8(&b[8..8 + n]).map_err(|_| Error("safetensors: header not utf8".into()))?)?;
    let body = &b[8 + n..];
    let mut out = Tensors::new();
    let mut meta = BTreeMap::new();
    let Json::Obj(m) = h else { crate::fta_bail!("safetensors: header not an object") };
    for (k, v) in m {
        if k == "__metadata__" {
            if let Json::Obj(mm) = v {
                for (a, b) in mm {
                    meta.insert(a, b.as_str().unwrap_or("").to_string());
                }
            }
            continue;
        }
        let dt = v.get("dtype").and_then(|d| d.as_str()).and_then(DType::from_st).ok_or(Error(format!("safetensors {k}: unknown dtype")))?;
        let shape: Vec<usize> = v.get("shape").map(|s| s.as_arr().iter().map(|x| x.as_f64().unwrap_or(0.0) as usize).collect()).unwrap_or_default();
        let off = v.get("data_offsets").map(|o| o.as_arr().to_vec()).unwrap_or_default();
        if off.len() != 2 {
            crate::fta_bail!("safetensors {k}: no data_offsets");
        }
        let (s, e) = (off[0].as_f64().unwrap_or(0.0) as usize, off[1].as_f64().unwrap_or(0.0) as usize);
        if e > body.len() || s > e || e - s != shape.iter().product::<usize>() * dt.size() {
            crate::fta_bail!("safetensors {k}: bad data_offsets");
        }
        out.insert(k, Tensor { dtype: dt, shape, data: body[s..e].to_vec() });
    }
    Ok((out, meta))
}
pub fn st_read(p: &Path) -> Res<Tensors> {
    st_parse(&read_file(p)?).map(|x| x.0).map_err(|e| Error(format!("{}: {e}", p.display())))
}
/// Serialize; data offsets padded so every tensor starts 64-byte aligned in the file body.
pub fn st_bytes(ts: &Tensors, meta: &BTreeMap<String, String>) -> Vec<u8> {
    let mut h = BTreeMap::new();
    let mut off = 0usize;
    let mut body: Vec<u8> = vec![];
    for (k, t) in ts {
        let pad = off.next_multiple_of(64) - off;
        body.extend(std::iter::repeat_n(0u8, pad));
        off += pad;
        h.insert(k.clone(), Json::Obj(BTreeMap::from([("dtype".to_string(), Json::Str(t.dtype.st_name().into())), ("shape".to_string(), Json::Arr(t.shape.iter().map(|&x| Json::Num(x as f64)).collect())), ("data_offsets".to_string(), Json::Arr(vec![Json::Num(off as f64), Json::Num((off + t.data.len()) as f64)]))])));
        body.extend(&t.data);
        off += t.data.len();
    }
    if !meta.is_empty() {
        h.insert("__metadata__".into(), Json::Obj(meta.iter().map(|(a, b)| (a.clone(), Json::Str(b.clone()))).collect()));
    }
    let mut hs = Json::Obj(h).dump().into_bytes();
    while (hs.len() + 8) % 64 != 0 {
        hs.push(b' ');
    }
    let mut b = (hs.len() as u64).to_le_bytes().to_vec();
    b.extend(hs);
    b.extend(body);
    b
}
pub fn st_write(p: &Path, ts: &Tensors) -> Res<()> {
    write_atomic(p, &st_bytes(ts, &BTreeMap::new()))
}

// ------------------------------------------------------------------ async log

/// One metric field: name + device scalar range (fp32) copied each cadence step.
pub struct LogField {
    pub name: String,
    pub src: Dev<f32>,
}

enum Msg {
    Slot(usize, u64),
    Ckpt(Box<CkptJob>),
    Stop,
}

/// Lagged, decimated metric logging through a pinned ring (`slots` slots, one event each).
pub struct AsyncLog {
    fields: Vec<LogField>,
    width: usize,
    ring: Arc<Pinned>,
    events: Arc<Vec<Event>>,
    slots: usize,
    next: usize,
    inflight: Arc<Mutex<Vec<bool>>>,
    pub every: u64,
    pub dropped: Arc<Mutex<u64>>,
    tx: mpsc::Sender<Msg>,
    th: Option<std::thread::JoinHandle<()>>,
    pub latest: Arc<Mutex<Vec<f32>>>,
}

impl AsyncLog {
    /// `out` = CSV file (header = step + field names); `every` = cadence in steps; `slots` = ring depth.
    pub fn new(ctx: &Ctx, fields: Vec<LogField>, out: Option<PathBuf>, every: u64, slots: usize) -> Res<AsyncLog> {
        let width: usize = fields.iter().map(|f| f.src.len).sum();
        let slots = slots.max(2);
        let ring = Arc::new(Pinned::new(ctx, slots * width * 4)?);
        let events = Arc::new((0..slots).map(|_| Event::new(false, ctx.is_cpu())).collect::<Res<Vec<_>>>()?);
        let inflight = Arc::new(Mutex::new(vec![false; slots]));
        let latest = Arc::new(Mutex::new(vec![0f32; width]));
        let (tx, rx) = mpsc::channel::<Msg>();
        let names: Vec<String> = fields.iter().flat_map(|f| if f.src.len == 1 { vec![f.name.clone()] } else { (0..f.src.len).map(|i| format!("{}[{i}]", f.name)).collect() }).collect();
        let (r2, e2, i2, l2) = (ring.clone(), events.clone(), inflight.clone(), latest.clone());
        let th = std::thread::Builder::new()
            .name("fta-async-io".into())
            .spawn(move || {
                let mut file = out.and_then(|p| {
                    if let Some(d) = p.parent() {
                        let _ = std::fs::create_dir_all(d);
                    }
                    std::fs::File::create(p).ok()
                });
                if let Some(f) = file.as_mut() {
                    use std::io::Write;
                    let _ = writeln!(f, "step,{}", names.join(","));
                }
                while let Ok(m) = rx.recv() {
                    match m {
                        Msg::Slot(k, step) => {
                            let _ = e2[k].sync();
                            let b = &r2.as_slice()[k * width * 4..(k + 1) * width * 4];
                            let v: Vec<f32> = from_bytes(b);
                            if let Some(f) = file.as_mut() {
                                use std::io::Write;
                                let _ = writeln!(f, "{step},{}", v.iter().map(|x| x.to_string()).collect::<Vec<_>>().join(","));
                            }
                            *l2.lock().unwrap() = v;
                            i2.lock().unwrap()[k] = false;
                        }
                        Msg::Ckpt(job) => job.write(),
                        Msg::Stop => break,
                    }
                }
            })
            .map_err(|e| Error(e.to_string()))?;
        Ok(AsyncLog { fields, width, ring, events, slots, next: 0, inflight, every: every.max(1), dropped: Arc::new(Mutex::new(0)), tx, th: Some(th), latest })
    }
    /// Call once per step from the step thread (outside graph capture). Off-cadence: nothing.
    /// On cadence: enqueue async D2H of all fields into the next ring slot + its event; if the
    /// writer has not drained that slot yet the record is dropped and counted (never grows).
    pub fn tick(&mut self, s: &Stream, step: u64) -> Res<()> {
        if step % self.every != 0 {
            return Ok(());
        }
        let k = self.next;
        if self.inflight.lock().unwrap()[k] {
            *self.dropped.lock().unwrap() += 1;
            return Ok(());
        }
        let mut at = k * self.width * 4;
        for f in &self.fields {
            self.ring.d2h_async(s, at, f.src)?;
            at += f.src.bytes();
        }
        s.record_into(&self.events[k])?;
        self.inflight.lock().unwrap()[k] = true;
        self.next = (k + 1) % self.slots;
        let _ = self.tx.send(Msg::Slot(k, step));
        Ok(())
    }
    /// Values of the last drained record (host side; lagged).
    pub fn latest(&self) -> Vec<f32> {
        self.latest.lock().unwrap().clone()
    }
    /// Queue a checkpoint job on the same writer thread.
    pub(crate) fn send_ckpt(&self, j: CkptJob) {
        let _ = self.tx.send(Msg::Ckpt(Box::new(j)));
    }
    /// Drain and stop the writer.
    pub fn finish(mut self) -> u64 {
        let _ = self.tx.send(Msg::Stop);
        if let Some(t) = self.th.take() {
            let _ = t.join();
        }
        *self.dropped.lock().unwrap()
    }
}
impl Drop for AsyncLog {
    fn drop(&mut self) {
        let _ = self.tx.send(Msg::Stop);
        if let Some(t) = self.th.take() {
            let _ = t.join();
        }
    }
}

// ------------------------------------------------------------------ async checkpoint

/// Named device ranges that make up a checkpoint (flat params, optimizer moments, AdamHyper,
/// StepCtl, sim state, normaliser stats...).
pub struct CkptPart {
    pub name: String,
    pub dtype: DType,
    pub src: Dev<u8>,
}

pub(crate) struct CkptJob {
    staging: Arc<Pinned>,
    ev: Arc<Event>,
    parts: Vec<(String, DType, usize, usize)>,
    path: PathBuf,
    keep: usize,
    busy: Arc<Mutex<bool>>,
    errors: Arc<Mutex<Vec<String>>>,
}
impl CkptJob {
    fn write(self) {
        let _ = self.ev.sync();
        let b = self.staging.as_slice();
        let mut ts = Tensors::new();
        for (n, dt, off, len) in &self.parts {
            ts.insert(n.clone(), Tensor { dtype: *dt, shape: vec![len / dt.size()], data: b[*off..off + len].to_vec() });
        }
        if let Err(e) = write_atomic(&self.path, &st_bytes(&ts, &BTreeMap::new())) {
            self.errors.lock().unwrap().push(e.0);
        }
        // keep last N
        if let Some(dir) = self.path.parent() {
            let mut v: Vec<PathBuf> = std::fs::read_dir(dir).map(|r| r.flatten().map(|e| e.path()).filter(|p| p.file_name().map(|f| f.to_string_lossy().starts_with("ckpt_") && f.to_string_lossy().ends_with(".safetensors")).unwrap_or(false)).collect()).unwrap_or_default();
            v.sort();
            while v.len() > self.keep {
                let _ = std::fs::remove_file(v.remove(0));
            }
        }
        *self.busy.lock().unwrap() = false;
    }
}

/// Asynchronous checkpointing: one pinned staging buffer sized once for all parts, async D2H on
/// the step stream, file writing on the async_io thread. A save while the previous one is still
/// being written is skipped (counted), never queued unboundedly.
pub struct AsyncCkpt {
    parts: Vec<CkptPart>,
    staging: Arc<Pinned>,
    ev: Arc<Event>,
    dir: PathBuf,
    pub keep: usize,
    busy: Arc<Mutex<bool>>,
    pub skipped: u64,
    pub errors: Arc<Mutex<Vec<String>>>,
}
impl AsyncCkpt {
    pub fn new(ctx: &Ctx, parts: Vec<CkptPart>, dir: PathBuf, keep: usize) -> Res<AsyncCkpt> {
        let total: usize = parts.iter().map(|p| p.src.len).sum();
        Ok(AsyncCkpt { parts, staging: Arc::new(Pinned::new(ctx, total)?), ev: Arc::new(Event::new(false, ctx.is_cpu())?), dir, keep: keep.max(1), busy: Arc::new(Mutex::new(false)), skipped: 0, errors: Arc::new(Mutex::new(vec![])) })
    }
    /// Enqueue a snapshot of every part (async D2H) and hand the file write to `log`'s thread.
    pub fn save(&mut self, s: &Stream, log: &AsyncLog, step: u64) -> Res<()> {
        if *self.busy.lock().unwrap() {
            self.skipped += 1;
            return Ok(());
        }
        *self.busy.lock().unwrap() = true;
        let mut at = 0;
        let mut meta = vec![];
        for p in &self.parts {
            self.staging.d2h_async(s, at, p.src)?;
            meta.push((p.name.clone(), p.dtype, at, p.src.len));
            at += p.src.len;
        }
        s.record_into(&self.ev)?;
        log.send_ckpt(CkptJob { staging: self.staging.clone(), ev: self.ev.clone(), parts: meta, path: self.dir.join(format!("ckpt_{step:012}.safetensors")), keep: self.keep, busy: self.busy.clone(), errors: self.errors.clone() });
        Ok(())
    }
    /// Newest checkpoint file in `dir`.
    pub fn latest(dir: &Path) -> Option<PathBuf> {
        let mut v: Vec<PathBuf> = std::fs::read_dir(dir).ok()?.flatten().map(|e| e.path()).filter(|p| p.extension().map(|x| x == "safetensors").unwrap_or(false)).collect();
        v.sort();
        v.pop()
    }
}

/// Restore checkpoint parts into device ranges (setup time, before graph capture).
pub fn load_ckpt(ctx: &Ctx, s: &Stream, path: &Path, parts: &[CkptPart]) -> Res<()> {
    let ts = st_read(path)?;
    for p in parts {
        let t = ts.get(&p.name).ok_or(Error(format!("checkpoint {}: no tensor {}", path.display(), p.name)))?;
        if t.data.len() != p.src.len {
            crate::fta_bail!("checkpoint {}: {} has {} bytes, buffer {}", path.display(), p.name, t.data.len(), p.src.len);
        }
        ctx.upload(s, p.src, &t.data)?;
    }
    s.sync()
}
