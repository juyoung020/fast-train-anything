//! Binary on-disk / pipe format written by the collector (hot path) and parsed by the CLI.
//!
//! Stream = sequence of frames `[tag: u32 LE][len: u32 LE][payload: len bytes]`.
//! Frames are self-delimiting so a reader can tail a file that is still being written.
//! Records are fixed-size [`RawRec`] (88 bytes, little-endian native layout) — no per-record
//! allocation or text formatting on the hot path; strings are interned once (STR frames always
//! precede the records that reference them).

pub const MAGIC: &[u8; 8] = b"FTAGT001";
pub const TAG_HEADER: u32 = 0;
pub const TAG_STR: u32 = 1;
pub const TAG_RECS: u32 = 2;
pub const TAG_STATS: u32 = 3;
pub const TAG_STATE: u32 = 4;
/// op: id, start, end, thread (u64 each), name (u32 len + bytes), payload (u32 len + bytes)
pub const TAG_OP: u32 = 5;
/// live device segments: ts, requested, live bytes, live count, peak (u64), reason u8, n u32, n x (addr, bytes, alloc ts)
pub const TAG_MEMSNAP: u32 = 6;
/// clock pair: tsc, host ns, CUPTI ns
pub const TAG_CALIB: u32 = 7;

pub mod kind {
    pub const KERNEL: u8 = 1;
    pub const MEMCPY: u8 = 2;
    pub const MEMSET: u8 = 3;
    pub const SYNC: u8 = 4;
    pub const RUNTIME: u8 = 5;
    pub const DRIVER: u8 = 6;
    pub const MARKER: u8 = 7;
    pub const OVERHEAD: u8 = 8;
    pub const DEVICE: u8 = 9;
    pub const CONTEXT: u8 = 10;
    pub const GRAPH: u8 = 11;
    pub const GRAPH_LAUNCH: u8 = 12;
    pub const EXTCORR: u8 = 13;
    pub const MEM: u8 = 14;
}

/// Fixed-size record. Field meaning depends on `kind`:
/// - KERNEL: grid/block/smem_dyn/regs, x = graph node id, y = graph id
/// - MEMCPY: sub = copy kind, src/dst = memory kinds, x = bytes
/// - MEMSET: x = bytes, src = memory kind
/// - SYNC: sub = sync type
/// - RUNTIME/DRIVER: name = api name id, y = OS thread id, x = return value
/// - MARKER: sub = flags (1 inst, 2 start, 4 end), x = marker id, y = thread id, start = timestamp
/// - OVERHEAD: name = overhead kind name id, y = thread id
/// - DEVICE: device id, name, x = global mem bytes, grid = [cc major, cc minor, SM count]
/// - CONTEXT: ctx, device
/// - GRAPH: sub = 1 graph created, 2 node created, 3 edge, 4 exec created, 5 graph cloned, 6 node cloned;
///   x = node/exec id, y = graph id, end = dependency node / original node / original graph, src = node type, start = ts
/// - GRAPH_LAUNCH: corr, x = exec id, y = thread, start = API entry ts
/// - EXTCORR: x = external id (op id), corr = CUPTI correlation id
/// - MEM: sub = 1 alloc, 2 free, 3 failed alloc; x = address, y = bytes, start = ts, end = thread, corr, name = API
#[repr(C)]
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RawRec {
    pub kind: u8,
    pub sub: u8,
    pub src: u8,
    pub dst: u8,
    pub device: u32,
    pub ctx: u32,
    pub stream: u32,
    pub corr: u32,
    pub name: u32,
    pub start: u64,
    pub end: u64,
    pub x: u64,
    pub grid: [u32; 3],
    pub block: [u32; 3],
    pub smem_dyn: u32,
    pub regs: u32,
    pub y: u64,
}
pub const REC_SIZE: usize = std::mem::size_of::<RawRec>();
const _: () = assert!(REC_SIZE == 88);

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Header {
    pub version: u32,
    pub pid: u32,
    /// CUPTI timestamp and Unix-epoch ns captured at the same instant (clock alignment).
    pub cupti_ts: u64,
    pub unix_ns: u64,
    pub cupti_version: u32,
}

/// Collector self-measurement (cumulative).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Stats {
    pub ts: u64,
    /// ns spent inside our buffer-completed callback.
    pub callback_ns: u64,
    pub records: u64,
    pub dropped: u64,
    pub buffers: u64,
}

/// Trace window state change (dormant ⇄ active), for on-demand sampling.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StateChange { pub ts: u64, pub active: bool }

pub fn frame(out: &mut Vec<u8>, tag: u32, payload: &[u8]) {
    out.extend_from_slice(&tag.to_le_bytes());
    out.extend_from_slice(&(payload.len() as u32).to_le_bytes());
    out.extend_from_slice(payload);
}

pub fn header_frame(out: &mut Vec<u8>, h: &Header) {
    let mut p = Vec::with_capacity(40);
    p.extend_from_slice(MAGIC);
    p.extend_from_slice(&h.version.to_le_bytes());
    p.extend_from_slice(&h.pid.to_le_bytes());
    p.extend_from_slice(&h.cupti_ts.to_le_bytes());
    p.extend_from_slice(&h.unix_ns.to_le_bytes());
    p.extend_from_slice(&h.cupti_version.to_le_bytes());
    p.extend_from_slice(&(REC_SIZE as u32).to_le_bytes());
    frame(out, TAG_HEADER, &p);
}

/// Append one interned string to a STR payload buffer.
pub fn push_str(payload: &mut Vec<u8>, id: u32, s: &[u8]) {
    payload.extend_from_slice(&id.to_le_bytes());
    payload.extend_from_slice(&(s.len() as u32).to_le_bytes());
    payload.extend_from_slice(s);
}

pub fn recs_frame(out: &mut Vec<u8>, recs: &[RawRec]) {
    out.extend_from_slice(&TAG_RECS.to_le_bytes());
    out.extend_from_slice(&((recs.len() * REC_SIZE) as u32).to_le_bytes());
    // SAFETY: RawRec is repr(C), Copy, no padding-dependent invariants; bytes are plain data.
    let bytes = unsafe { std::slice::from_raw_parts(recs.as_ptr() as *const u8, recs.len() * REC_SIZE) };
    out.extend_from_slice(bytes);
}

pub fn stats_frame(out: &mut Vec<u8>, s: &Stats) {
    let mut p = [0u8; 40];
    for (i, v) in [s.ts, s.callback_ns, s.records, s.dropped, s.buffers].iter().enumerate() { p[i * 8..i * 8 + 8].copy_from_slice(&v.to_le_bytes()); }
    frame(out, TAG_STATS, &p);
}

pub fn state_frame(out: &mut Vec<u8>, s: &StateChange) {
    let mut p = [0u8; 9];
    p[..8].copy_from_slice(&s.ts.to_le_bytes());
    p[8] = s.active as u8;
    frame(out, TAG_STATE, &p);
}

fn u32le(b: &[u8], o: usize) -> u32 { u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) }
fn u64le(b: &[u8], o: usize) -> u64 { u64::from_le_bytes(b[o..o + 8].try_into().unwrap()) }

/// Decoded trace (accumulates across incremental `push` calls).
#[derive(Debug, Default, Clone)]
pub struct Decoded {
    pub header: Option<Header>,
    pub strings: Vec<String>,
    pub recs: Vec<RawRec>,
    pub stats: Stats,
    pub states: Vec<StateChange>,
    pub ops: Vec<OpRaw>,
    pub memsnaps: Vec<MemSnapRaw>,
    /// (tsc, host ns, CUPTI ns)
    pub calib: Vec<(u64, u64, u64)>,
}

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OpRaw { pub id: u64, pub start: u64, pub end: u64, pub thread: u64, pub name: String, pub payload: Vec<u8> }

#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct MemSnapRaw { pub ts: u64, pub requested: u64, pub live_bytes: u64, pub live_count: u64, pub peak: u64, pub reason: u8, pub segs: Vec<(u64, u64, u64)> }

impl Decoded {
    pub fn str(&self, id: u32) -> &str { self.strings.get(id as usize).map(|s| s.as_str()).unwrap_or("") }
}

/// Streaming decoder: feed arbitrary byte chunks; complete frames are decoded, partial tails kept.
#[derive(Debug, Default)]
pub struct Decoder { pending: Vec<u8>, pub out: Decoded }

#[derive(Debug)]
pub struct FormatError(pub String);
impl std::fmt::Display for FormatError { fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result { write!(f, "trace format: {}", self.0) } }
impl std::error::Error for FormatError {}

impl Decoder {
    pub fn new() -> Self { Self::default() }

    /// Returns number of records decoded from this chunk.
    pub fn push(&mut self, chunk: &[u8]) -> Result<usize, FormatError> {
        let mut buf = std::mem::take(&mut self.pending);
        let data: &[u8] = if buf.is_empty() { chunk } else { buf.extend_from_slice(chunk); &buf };
        let mut o = 0;
        let mut n = 0;
        while data.len() - o >= 8 {
            let tag = u32le(data, o);
            let len = u32le(data, o + 4) as usize;
            if data.len() - o - 8 < len { break; }
            let p = &data[o + 8..o + 8 + len];
            n += self.frame(tag, p)?;
            o += 8 + len;
        }
        self.pending = data[o..].to_vec();
        Ok(n)
    }

    pub fn has_partial(&self) -> bool { !self.pending.is_empty() }

    fn frame(&mut self, tag: u32, p: &[u8]) -> Result<usize, FormatError> {
        match tag {
            TAG_HEADER => {
                if p.len() < 40 || &p[..8] != MAGIC { return Err(FormatError("bad header/magic".into())); }
                if u32le(p, 36) as usize != REC_SIZE { return Err(FormatError(format!("record size {} != {REC_SIZE}", u32le(p, 36)))); }
                self.out.header = Some(Header { version: u32le(p, 8), pid: u32le(p, 12), cupti_ts: u64le(p, 16), unix_ns: u64le(p, 24), cupti_version: u32le(p, 32) });
            }
            TAG_STR => {
                let mut o = 0;
                while o + 8 <= p.len() {
                    let id = u32le(p, o) as usize;
                    let l = u32le(p, o + 4) as usize;
                    let s = String::from_utf8_lossy(&p[o + 8..(o + 8 + l).min(p.len())]).into_owned();
                    if self.out.strings.len() <= id { self.out.strings.resize(id + 1, String::new()); }
                    self.out.strings[id] = s;
                    o += 8 + l;
                }
            }
            TAG_RECS => {
                if p.len() % REC_SIZE != 0 { return Err(FormatError("records frame not multiple of record size".into())); }
                let n = p.len() / REC_SIZE;
                self.out.recs.reserve(n);
                for i in 0..n {
                    // SAFETY: bounds checked; read_unaligned handles arbitrary alignment.
                    let r = unsafe { std::ptr::read_unaligned(p.as_ptr().add(i * REC_SIZE) as *const RawRec) };
                    self.out.recs.push(r);
                }
                return Ok(n);
            }
            TAG_STATS if p.len() >= 40 => {
                self.out.stats = Stats { ts: u64le(p, 0), callback_ns: u64le(p, 8), records: u64le(p, 16), dropped: u64le(p, 24), buffers: u64le(p, 32) };
            }
            TAG_STATE if p.len() >= 9 => self.out.states.push(StateChange { ts: u64le(p, 0), active: p[8] != 0 }),
            TAG_OP if p.len() >= 40 => {
                let nl = u32le(p, 32) as usize;
                if p.len() < 40 + nl { return Ok(0); }
                let name = String::from_utf8_lossy(&p[36..36 + nl]).into_owned();
                let pl = u32le(p, 36 + nl) as usize;
                let payload = p.get(40 + nl..40 + nl + pl).map(|x| x.to_vec()).unwrap_or_default();
                self.out.ops.push(OpRaw { id: u64le(p, 0), start: u64le(p, 8), end: u64le(p, 16), thread: u64le(p, 24), name, payload });
            }
            TAG_MEMSNAP if p.len() >= 45 => {
                let n = u32le(p, 41) as usize;
                let segs = (0..n).filter(|i| 45 + i * 24 + 24 <= p.len()).map(|i| (u64le(p, 45 + i * 24), u64le(p, 53 + i * 24), u64le(p, 61 + i * 24))).collect();
                self.out.memsnaps.push(MemSnapRaw { ts: u64le(p, 0), requested: u64le(p, 8), live_bytes: u64le(p, 16), live_count: u64le(p, 24), peak: u64le(p, 32), reason: p[40], segs });
            }
            TAG_CALIB if p.len() >= 24 => self.out.calib.push((u64le(p, 0), u64le(p, 8), u64le(p, 16))),
            _ => {} // unknown frames are skipped (forward compatible)
        }
        Ok(0)
    }
}

/// Decode a whole file, streaming in 4 MiB chunks.
pub fn read_file(path: &std::path::Path) -> std::io::Result<Decoded> {
    use std::io::Read;
    let mut f = std::fs::File::open(path)?;
    let mut d = Decoder::new();
    let mut buf = vec![0u8; 4 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 { break; }
        d.push(&buf[..n]).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
    }
    Ok(d.out)
}

/// Tails a growing trace file (for analyzing while the target runs).
pub struct Tail { f: std::fs::File, pub dec: Decoder, buf: Vec<u8> }
impl Tail {
    pub fn open(path: &std::path::Path) -> std::io::Result<Self> { Ok(Tail { f: std::fs::File::open(path)?, dec: Decoder::new(), buf: vec![0u8; 1 << 20] }) }
    /// Read everything appended since last call. Returns new record count.
    pub fn poll(&mut self) -> std::io::Result<usize> {
        use std::io::Read;
        let mut total = 0;
        loop {
            let n = self.f.read(&mut self.buf)?;
            if n == 0 { return Ok(total); }
            total += self.dec.push(&self.buf[..n]).map_err(|e| std::io::Error::new(std::io::ErrorKind::InvalidData, e))?;
        }
    }
}
