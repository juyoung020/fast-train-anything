//! OpenTelemetry Profiles output (OTLP, `opentelemetry.proto.profiles.v1development`, proto v1.12.0),
//! written with our own protobuf encoder (`perfetto::Pb`).
//!
//! `profiles.otlp.pb` is an `ExportProfilesServiceRequest` (= `ProfilesData` wire layout): one resource
//! (service.name = target executable, host.name, process.command_line), scope `fta-prof`, and two profiles:
//! * CPU samples: sample_type (samples, count), period (cpu, nanoseconds); stacks leaf first; attributes
//!   `thread.id` and `thread.state` (running / ready / waiting:<reason>); per-sample timestamps.
//! * GPU time: sample_type (gpu_time, nanoseconds); stack = [kernel/copy name, kind, stream]; one value and
//!   timestamp per device operation.
//!
//! Dictionary rules from the spec: every table has its zero value at index 0, no duplicates (interned).
//! Session timestamps are monotonic; they are anchored to wall clock at `wall_end_unix_ns` (time the
//! profile was written) minus the profile span. `post` sends the payload to an OTLP/HTTP endpoint
//! (`http://host:4318/v1development/profiles`, `application/x-protobuf`).
use crate::output::Bundle;
use crate::perfetto::Pb;
use fta_prof_model::{CpuState, Frame, Lang};
use std::collections::HashMap;

fn pb() -> Pb { Pb::default() }
fn packed_u(f: u32, v: impl IntoIterator<Item = u64>) -> Pb { let mut b = pb(); for x in v { b.varint(x); } let mut o = pb(); if !b.0.is_empty() { o.bytes(f, &b.0); } o }
fn packed_fixed64(f: u32, v: &[u64]) -> Pb { let mut o = pb(); if !v.is_empty() { let mut b = Vec::with_capacity(v.len() * 8); for x in v { b.extend_from_slice(&x.to_le_bytes()); } o.bytes(f, &b); } o }
fn cat(mut a: Pb, b: Pb) -> Pb { a.0.extend(b.0); a }

#[derive(Default)]
struct Dict {
    strings: Vec<String>, s_ix: HashMap<String, u64>,
    mappings: Vec<Vec<u8>>, m_ix: HashMap<String, u64>,
    functions: Vec<Vec<u8>>, f_ix: HashMap<(u64, u64), u64>,
    locations: Vec<Vec<u8>>, l_ix: HashMap<Vec<u8>, u64>,
    stacks: Vec<Vec<u8>>, st_ix: HashMap<Vec<u64>, u64>,
    attrs: Vec<Vec<u8>>, a_ix: HashMap<Vec<u8>, u64>,
}
impl Dict {
    fn new() -> Self {
        let mut d = Dict::default();
        d.str("");
        d.mappings.push(vec![]); d.functions.push(vec![]); d.locations.push(vec![]); d.stacks.push(vec![]); d.attrs.push(vec![]);
        d
    }
    fn str(&mut self, s: &str) -> u64 {
        if let Some(&i) = self.s_ix.get(s) { return i; }
        let i = self.strings.len() as u64; self.strings.push(s.into()); self.s_ix.insert(s.into(), i); i
    }
    fn mapping(&mut self, module: &str) -> u64 {
        if module.is_empty() { return 0; }
        if let Some(&i) = self.m_ix.get(module) { return i; }
        let mut m = pb(); let s = self.str(module); m.u64(4, s);   // filename_strindex
        let i = self.mappings.len() as u64; self.mappings.push(m.0); self.m_ix.insert(module.into(), i); i
    }
    fn function(&mut self, name: &str, file: &str) -> u64 {
        let (n, f) = (self.str(name), self.str(file));
        if let Some(&i) = self.f_ix.get(&(n, f)) { return i; }
        let mut m = pb(); if n != 0 { m.u64(1, n); m.u64(2, n); } if f != 0 { m.u64(3, f); }
        let i = self.functions.len() as u64; self.functions.push(m.0); self.f_ix.insert((n, f), i); i
    }
    fn location(&mut self, fr: &Frame) -> u64 {
        let module = if fr.lang == Lang::Python { "python" } else { fr.module.as_str() };
        let mi = self.mapping(module);
        let fi = self.function(&fr.func, fr.file.as_deref().unwrap_or(""));
        let mut line = pb(); line.u64(1, fi); if let Some(l) = fr.line { line.i64(2, l as i64); }
        let mut m = pb(); if mi != 0 { m.u64(1, mi); } m.msg(3, line);
        if let Some(&i) = self.l_ix.get(&m.0) { return i; }
        let i = self.locations.len() as u64; self.l_ix.insert(m.0.clone(), i); self.locations.push(m.0); i
    }
    fn stack(&mut self, locs: Vec<u64>) -> u64 {
        if let Some(&i) = self.st_ix.get(&locs) { return i; }
        let m = packed_u(1, locs.iter().copied());
        let i = self.stacks.len() as u64; self.stacks.push(m.0); self.st_ix.insert(locs, i); i
    }
    fn attr(&mut self, key: &str, v: AttrVal) -> u64 {
        let k = self.str(key);
        let mut any = pb();
        match v { AttrVal::S(s) => { any.str(1, &s); } AttrVal::I(x) => { any.i64(3, x); } }
        let mut m = pb(); m.u64(1, k); m.msg(2, any);
        if let Some(&i) = self.a_ix.get(&m.0) { return i; }
        let i = self.attrs.len() as u64; self.a_ix.insert(m.0.clone(), i); self.attrs.push(m.0); i
    }
    fn encode(self) -> Pb {
        let mut d = pb();
        for m in self.mappings { d.bytes(1, &m); }
        for m in self.locations { d.bytes(2, &m); }
        for m in self.functions { d.bytes(3, &m); }
        d.bytes(4, &[]); // link_table[0] = Link{}
        for s in &self.strings { d.str(5, s); }
        for m in self.attrs { d.bytes(6, &m); }
        for m in self.stacks { d.bytes(7, &m); }
        d
    }
}
enum AttrVal { S(String), I(i64) }

fn value_type(d: &mut Dict, ty: &str, unit: &str) -> Pb { let mut m = pb(); let (t, u) = (d.str(ty), d.str(unit)); m.u64(1, t); m.u64(2, u); m }
fn kv(key: &str, val: &str) -> Pb { let mut any = pb(); any.str(1, val); let mut m = pb(); m.str(1, key); m.msg(2, any); m }

struct Group { stack: u64, attrs: Vec<u64>, values: Vec<u64>, ts: Vec<u64> }
fn sample(g: &Group, with_values: bool) -> Pb {
    let mut m = pb();
    if g.stack != 0 { m.u64(1, g.stack); }
    m = cat(m, packed_u(2, g.attrs.iter().copied()));
    if with_values { m = cat(m, packed_u(4, g.values.iter().copied())); }
    cat(m, packed_fixed64(5, &g.ts))
}

pub struct Encoded { pub bytes: Vec<u8>, pub cpu_samples: usize, pub gpu_samples: usize, pub stacks: usize, pub locations: usize, pub strings: usize }

pub fn encode(b: &Bundle, wall_end_unix_ns: u64) -> Encoded {
    let s = &b.session;
    // span of the exported events only (device counters may be on another clock)
    let t0 = s.gpu.iter().filter(|e| e.kind.is_device_work()).map(|e| e.start_ns).chain(s.cpu.iter().map(|c| c.ts_ns)).min().unwrap_or(0);
    let tend = s.gpu.iter().filter(|e| e.kind.is_device_work()).map(|e| e.end_ns).chain(s.cpu.iter().map(|c| c.ts_ns)).max().unwrap_or(t0).max(t0);
    let unix0 = wall_end_unix_ns.saturating_sub(tend - t0);
    let to_unix = |ns: u64| unix0 + ns.saturating_sub(t0);
    let mut d = Dict::new();
    let mut profiles: Vec<Pb> = vec![];
    let pid_seed = (wall_end_unix_ns ^ (s.cpu.len() as u64) << 20 ^ s.gpu.len() as u64).to_le_bytes();
    let profile_id = |k: u8| -> Vec<u8> { let mut v = pid_seed.to_vec(); v.extend_from_slice(&(k as u64 + 1).wrapping_mul(0x9e3779b97f4a7c15).to_le_bytes()); v };

    // CPU samples
    let mut cpu_n = 0;
    if !s.cpu.is_empty() {
        let mut groups: Vec<Group> = vec![];
        let mut gix: HashMap<(u64, Vec<u64>), usize> = HashMap::new();
        let mut per_thread: HashMap<u64, Vec<u64>> = HashMap::new();
        for c in &s.cpu {
            let locs: Vec<u64> = c.stack.iter().rev().map(|f| d.location(f)).collect(); // leaf first
            let st = d.stack(locs);
            let state = match &c.state { CpuState::Running => "running".to_string(), CpuState::Ready => "ready".into(), CpuState::Waiting { reason } => format!("waiting:{reason}") };
            let attrs = vec![d.attr("thread.id", AttrVal::I(c.thread as i64)), d.attr("thread.state", AttrVal::S(state))];
            let i = *gix.entry((st, attrs.clone())).or_insert_with(|| { groups.push(Group { stack: st, attrs, values: vec![], ts: vec![] }); groups.len() - 1 });
            groups[i].values.push(1);
            groups[i].ts.push(to_unix(c.ts_ns));
            per_thread.entry(c.thread).or_default().push(c.ts_ns);
            cpu_n += 1;
        }
        // sampling period: median interval between consecutive samples of a thread
        let mut gaps: Vec<u64> = per_thread.values_mut().flat_map(|v| { v.sort_unstable(); v.windows(2).map(|w| w[1] - w[0]).filter(|&g| g > 0).collect::<Vec<_>>() }).collect();
        gaps.sort_unstable();
        let period = gaps.get(gaps.len() / 2).copied().unwrap_or(0);
        let mut p = pb();
        let st = value_type(&mut d, "samples", "count");
        p.msg(1, st);
        for g in &groups { p.msg(2, sample(g, true)); }
        p.fixed64(3, unix0); p.u64(4, tend - t0);
        let pt = value_type(&mut d, "cpu", "nanoseconds");
        p.msg(5, pt);
        if period > 0 { p.i64(6, period as i64); }
        p.bytes(7, &profile_id(0));
        profiles.push(p);
    }
    // GPU device work
    let mut gpu_n = 0;
    if s.gpu.iter().any(|e| e.kind.is_device_work()) {
        let mut groups: Vec<Group> = vec![];
        let mut gix: HashMap<u64, usize> = HashMap::new();
        for e in s.gpu.iter().filter(|e| e.kind.is_device_work()) {
            let fr = |func: String, module: &str| Frame { func, module: module.into(), ..Default::default() };
            let locs = vec![d.location(&fr(e.kind.name(), "gpu")), d.location(&fr(e.kind.category().into(), "gpu")), d.location(&fr(format!("stream {}", e.stream), "gpu"))];
            let st = d.stack(locs);
            let i = *gix.entry(st).or_insert_with(|| { groups.push(Group { stack: st, attrs: vec![], values: vec![], ts: vec![] }); groups.len() - 1 });
            groups[i].values.push(e.dur_ns());
            groups[i].ts.push(to_unix(e.start_ns));
            gpu_n += 1;
        }
        let mut p = pb();
        let st = value_type(&mut d, "gpu_time", "nanoseconds");
        p.msg(1, st);
        for g in &groups { p.msg(2, sample(g, true)); }
        p.fixed64(3, unix0); p.u64(4, tend - t0);
        p.bytes(7, &profile_id(1));
        profiles.push(p);
    }
    let (stacks, locations, strings) = (d.stacks.len() - 1, d.locations.len() - 1, d.strings.len());
    // resource + scope
    let exe = s.meta.cmd.first().map(|c| c.rsplit(['/', '\\']).next().unwrap_or(c).to_string()).unwrap_or_else(|| "unknown".into());
    let mut res = pb();
    res.msg(1, kv("service.name", &exe));
    if !s.meta.host.is_empty() { res.msg(1, kv("host.name", &s.meta.host)); }
    if !s.meta.cmd.is_empty() { res.msg(1, kv("process.command_line", &s.meta.cmd.join(" "))); }
    if !s.meta.gpu_name.is_empty() { res.msg(1, kv("gpu.name", &s.meta.gpu_name)); }
    let mut scope = pb(); scope.str(1, "fta-prof"); scope.str(2, env!("CARGO_PKG_VERSION"));
    let mut sp = pb(); sp.msg(1, scope);
    for p in profiles { sp.msg(2, p); }
    let mut rp = pb(); rp.msg(1, res); rp.msg(2, sp);
    let mut out = pb(); out.msg(1, rp); out.msg(2, d.encode());
    Encoded { bytes: out.0, cpu_samples: cpu_n, gpu_samples: gpu_n, stacks, locations, strings }
}

pub fn unix_now_ns() -> u64 { std::time::SystemTime::now().duration_since(std::time::UNIX_EPOCH).map(|d| d.as_nanos() as u64).unwrap_or(0) }

/// POST the payload to an OTLP/HTTP profiles endpoint (plain http). Returns the HTTP status line.
pub fn post(url: &str, body: &[u8]) -> Result<String, String> {
    use std::io::{Read, Write};
    let rest = url.strip_prefix("http://").ok_or("only http:// endpoints are supported")?;
    let (hostport, path) = match rest.find('/') { Some(i) => (&rest[..i], &rest[i..]), None => (rest, "/v1development/profiles") };
    let addr = if hostport.contains(':') { hostport.to_string() } else { format!("{hostport}:4318") };
    let mut c = std::net::TcpStream::connect(&addr).map_err(|e| format!("{addr}: {e}"))?;
    c.set_read_timeout(Some(std::time::Duration::from_secs(10))).ok();
    let hdr = format!("POST {path} HTTP/1.1\r\nHost: {hostport}\r\nContent-Type: application/x-protobuf\r\nContent-Length: {}\r\nConnection: close\r\n\r\n", body.len());
    c.write_all(hdr.as_bytes()).and_then(|_| c.write_all(body)).map_err(|e| e.to_string())?;
    let mut resp = vec![];
    let _ = c.read_to_end(&mut resp);
    let line = String::from_utf8_lossy(&resp).lines().next().unwrap_or("").to_string();
    if line.split_whitespace().nth(1).is_some_and(|c| c.starts_with('2')) { Ok(line) } else { Err(format!("endpoint answered: {line}")) }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use fta_prof_model::*;

    /// Minimal protobuf reader for the tests: field -> list of raw values.
    pub fn fields(b: &[u8]) -> Vec<(u32, u8, Vec<u8>, u64)> {
        let mut v = vec![]; let mut p = 0;
        let rd = |p: &mut usize| -> u64 { let (mut r, mut s) = (0u64, 0); loop { let x = b[*p]; *p += 1; r |= ((x & 0x7f) as u64) << s; s += 7; if x & 0x80 == 0 { return r; } } };
        while p < b.len() {
            let k = rd(&mut p); let (f, wt) = ((k >> 3) as u32, (k & 7) as u8);
            match wt { 0 => { let x = rd(&mut p); v.push((f, 0, vec![], x)); } 1 => { v.push((f, 1, b[p..p + 8].to_vec(), 0)); p += 8; } 2 => { let n = rd(&mut p) as usize; v.push((f, 2, b[p..p + n].to_vec(), 0)); p += n; } _ => panic!("wt {wt}") }
        }
        v
    }
    fn get(b: &[u8], f: u32) -> Vec<Vec<u8>> { fields(b).into_iter().filter(|x| x.0 == f).map(|x| x.2).collect() }

    #[test]
    fn structure_follows_profiles_proto() {
        let mut s = Session::default();
        s.meta.cmd = vec!["C:\\x\\train.exe".into()];
        let st = |f: &[&str]| f.iter().map(|x| Frame { func: x.to_string(), module: "train.exe".into(), ..Default::default() }).collect::<Vec<_>>();
        for i in 0..10u64 { s.cpu.push(CpuSample { ts_ns: 1_000_000 + i * 4_000_000, thread: 7, state: CpuState::Running, stack: st(&["main", "step", if i % 2 == 0 { "gemm" } else { "relu" }]) }); }
        s.gpu.push(GpuEvent { kind: GpuEventKind::Kernel { name: "k".into(), grid: [1; 3], block: [1; 3], smem_dyn: 0, regs: 0, graph_node: None }, start_ns: 2_000_000, end_ns: 2_500_000, stream: 3, ..Default::default() });
        let b = Bundle { session: s, ..Default::default() };
        let e = encode(&b, 1_800_000_000_000_000_000);
        assert_eq!((e.cpu_samples, e.gpu_samples), (10, 1));
        let top = fields(&e.bytes);
        assert_eq!(top.iter().map(|x| x.0).collect::<Vec<_>>(), vec![1, 2]);
        let dict = &get(&e.bytes, 2)[0];
        let strings: Vec<String> = get(dict, 5).into_iter().map(|x| String::from_utf8(x).unwrap()).collect();
        assert_eq!(strings[0], "");                    // string_table[0] = ""
        for f in [1u32, 2, 3, 6, 7] { assert!(get(dict, f)[0].is_empty(), "table {f}[0] must be the zero value"); }
        // stacks are leaf first: the first location of a CPU stack names gemm/relu
        let locs = get(dict, 2);
        let funcs = get(dict, 3);
        let name_of_loc = |li: usize| { let line = &get(&locs[li], 3)[0]; let fi = fields(line).iter().find(|x| x.0 == 1).unwrap().3 as usize; let ni = fields(&funcs[fi]).iter().find(|x| x.0 == 1).unwrap().3 as usize; strings[ni].clone() };
        let stacks = get(dict, 7);
        let mut leafs = vec![];
        for stck in &stacks[1..] { let packed = &get(stck, 1)[0]; leafs.push(name_of_loc(packed[0] as usize)); }
        assert!(leafs.contains(&"gemm".to_string()) && leafs.contains(&"relu".to_string()) && leafs.contains(&"k".to_string()), "{leafs:?}");
        let rp = &get(&e.bytes, 1)[0];
        let sp = &get(rp, 2)[0];
        let profs = get(sp, 2);
        assert_eq!(profs.len(), 2);
        let cpu = &profs[0];
        let period = fields(cpu).iter().find(|x| x.0 == 6).unwrap().3;
        assert_eq!(period, 4_000_000);
        let samples = get(cpu, 2);
        assert_eq!(samples.len(), 2); // gemm and relu stacks, one thread/state
        let ts = &get(&samples[0], 5)[0];
        assert_eq!(ts.len(), 5 * 8);
        let t_first = u64::from_le_bytes(ts[..8].try_into().unwrap());
        let start = u64::from_le_bytes(fields(cpu).iter().find(|x| x.0 == 3).unwrap().2.clone().try_into().unwrap());
        assert_eq!(t_first - start, 0); // first sample is the profile start (t0)
    }

    #[test]
    fn post_to_otlp_http_endpoint() {
        use std::io::{Read, Write};
        let l = std::net::TcpListener::bind("127.0.0.1:0").unwrap();
        let port = l.local_addr().unwrap().port();
        let h = std::thread::spawn(move || {
            let (mut c, _) = l.accept().unwrap();
            let mut buf = vec![0u8; 65536]; let mut got = vec![];
            loop { let n = c.read(&mut buf).unwrap(); got.extend_from_slice(&buf[..n]); let t = String::from_utf8_lossy(&got).to_string();
                if let Some(i) = t.find("\r\n\r\n") { let len: usize = t.lines().find_map(|l| l.strip_prefix("Content-Length: ")).unwrap().trim().parse().unwrap(); if got.len() >= i + 4 + len { break; } } }
            c.write_all(b"HTTP/1.1 200 OK\r\nContent-Length: 0\r\n\r\n").unwrap();
            String::from_utf8_lossy(&got).to_string()
        });
        let r = post(&format!("http://127.0.0.1:{port}/v1development/profiles"), b"\x0a\x00").unwrap();
        let req = h.join().unwrap();
        assert!(r.contains("200"));
        assert!(req.starts_with("POST /v1development/profiles HTTP/1.1") && req.contains("Content-Type: application/x-protobuf"));
    }
}
