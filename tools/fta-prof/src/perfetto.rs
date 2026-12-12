//! Perfetto native trace (`trace.perfetto-trace`), written with our own minimal protobuf encoder.
//!
//! One packet sequence; strings (event names, categories, annotation names) are interned
//! (`InternedData`) and timestamps are delta-encoded on a sequence-scoped incremental clock
//! (`ClockSnapshot` clock 64, `is_incremental`, anchored to BOOTTIME), so a trace with millions
//! of kernels stays small. Tracks: one per host thread (CUDA API slices + CPU samples as
//! instants), one per GPU stream (kernels / copies), device counters, and fta-prof analysis
//! (steps, GPU idle gaps). API -> device work flows by correlation id.
//! Field numbers follow perfetto/protos/perfetto/trace (trace_packet.proto, track_event.proto,
//! track_descriptor.proto, interned_data.proto, clock_snapshot.proto).
use crate::output::Bundle;
use fta_prof_model::{CpuState, GpuEventKind};
use std::collections::HashMap;

/// Protobuf writer.
#[derive(Default)]
pub struct Pb(pub Vec<u8>);
impl Pb {
    pub fn varint(&mut self, mut v: u64) { while v >= 0x80 { self.0.push((v as u8) | 0x80); v >>= 7; } self.0.push(v as u8); }
    fn key(&mut self, field: u32, wt: u8) { self.varint(((field as u64) << 3) | wt as u64); }
    pub fn u64(&mut self, f: u32, v: u64) -> &mut Self { self.key(f, 0); self.varint(v); self }
    pub fn i64(&mut self, f: u32, v: i64) -> &mut Self { self.key(f, 0); self.varint(v as u64); self }
    pub fn bool(&mut self, f: u32, v: bool) -> &mut Self { self.u64(f, v as u64) }
    pub fn f64(&mut self, f: u32, v: f64) -> &mut Self { self.key(f, 1); self.0.extend_from_slice(&v.to_le_bytes()); self }
    pub fn fixed64(&mut self, f: u32, v: u64) -> &mut Self { self.key(f, 1); self.0.extend_from_slice(&v.to_le_bytes()); self }
    pub fn bytes(&mut self, f: u32, b: &[u8]) -> &mut Self { self.key(f, 2); self.varint(b.len() as u64); self.0.extend_from_slice(b); self }
    pub fn str(&mut self, f: u32, s: &str) -> &mut Self { self.bytes(f, s.as_bytes()) }
    pub fn msg(&mut self, f: u32, m: Pb) -> &mut Self { self.bytes(f, &m.0) }
}
fn pb() -> Pb { Pb::default() }

// TracePacket
const P_CLOCK_SNAPSHOT: u32 = 6;
const P_TIMESTAMP: u32 = 8;
const P_SEQ_ID: u32 = 10;
const P_TRACK_EVENT: u32 = 11;
const P_INTERNED: u32 = 12;
const P_SEQ_FLAGS: u32 = 13;
const P_DEFAULTS: u32 = 59;
const P_TRACK_DESC: u32 = 60;
const SEQ_CLEARED: u64 = 1;
const SEQ_NEEDS: u64 = 2;
// TrackEvent
const E_CAT_IIDS: u32 = 3;
const E_DEBUG: u32 = 4;
const E_TYPE: u32 = 9;
const E_NAME_IID: u32 = 10;
const E_TRACK: u32 = 11;
const E_DCOUNTER: u32 = 44;
const E_FLOW: u32 = 47;
const E_TFLOW: u32 = 48;
const T_BEGIN: u64 = 1;
const T_END: u64 = 2;
const T_INSTANT: u64 = 3;
const T_COUNTER: u64 = 4;
const CLOCK_ID: u64 = 64;
const SEQ: u64 = 1;

#[derive(Clone)]
enum Arg { U(u64), S(String) }

struct Ev { ts: u64, ty: u64, track: u64, name: String, cat: &'static str, flow: Option<u64>, tflow: Option<u64>, value: f64, args: Vec<(&'static str, Arg)>, other: u64 }

#[derive(Default)]
struct Interner { map: HashMap<String, u64>, fresh: Vec<(u64, String)> }
impl Interner {
    fn iid(&mut self, s: &str) -> u64 {
        if let Some(&i) = self.map.get(s) { return i; }
        let i = self.map.len() as u64 + 1;
        self.map.insert(s.to_string(), i);
        self.fresh.push((i, s.to_string()));
        i
    }
}

fn track(uuid: u64, name: &str, parent: Option<u64>) -> Pb {
    let mut t = pb();
    t.u64(1, uuid).str(2, name);
    if let Some(p) = parent { t.u64(5, p); }
    t
}

/// Encode the bundle as a Perfetto protobuf trace.
pub fn encode(b: &Bundle) -> Vec<u8> {
    let s = &b.session;
    let t0 = s.t0();
    let mut out = pb();
    let packet = |out: &mut Pb, p: Pb| { out.msg(1, p); };
    // sequence start: clear incremental state, all timestamps on clock 64 (incremental)
    let mut first = pb();
    first.u64(P_SEQ_ID, SEQ).u64(P_SEQ_FLAGS, SEQ_CLEARED).msg(P_DEFAULTS, { let mut d = pb(); d.u64(58, CLOCK_ID); d });
    packet(&mut out, first);
    let mut snap = pb();
    let mut c_boot = pb(); c_boot.u64(1, 6).u64(2, t0);
    let mut c_inc = pb(); c_inc.u64(1, CLOCK_ID).u64(2, 0).bool(3, true).u64(4, 1);
    let mut cs = pb(); cs.msg(1, c_boot).msg(1, c_inc).u64(2, 6);
    snap.u64(P_SEQ_ID, SEQ).u64(P_TIMESTAMP, t0).u64(58, 6).msg(P_CLOCK_SNAPSHOT, cs);
    packet(&mut out, snap);
    // tracks
    const HOST: u64 = 1; const GPU: u64 = 2; const DEV: u64 = 3; const ANA: u64 = 4;
    let proc_track = |uuid: u64, pid: u64, name: &str| { let mut t = track(uuid, name, None); let mut p = pb(); p.u64(1, pid).str(6, name); t.msg(3, p); t };
    let mut descs = vec![proc_track(HOST, 1, "Host"), proc_track(GPU, 2, &format!("GPU {}", s.meta.gpu_name)), proc_track(DEV, 3, "Device counters"), proc_track(ANA, 4, "fta-prof analysis")];
    let mut threads: Vec<u64> = s.gpu.iter().filter(|e| !e.kind.is_device_work()).map(|e| e.thread.unwrap_or(0)).chain(s.cpu.iter().map(|c| c.thread)).collect();
    threads.sort_unstable(); threads.dedup();
    // small track uuids keep every event's varint short
    let th_index: HashMap<u64, u64> = threads.iter().enumerate().map(|(i, &t)| (t, 16 + i as u64)).collect();
    let th_uuid = |t: u64| th_index[&t];
    for &t in &threads {
        let mut d = track(th_uuid(t), &format!("thread {t}"), None);
        let mut td = pb(); td.u64(1, 1).u64(2, t & 0x7fff_ffff).str(5, &format!("thread {t}"));
        d.msg(4, td);
        descs.push(d);
    }
    let mut streams: Vec<u32> = s.gpu.iter().filter(|e| e.kind.is_device_work()).map(|e| e.stream).collect();
    streams.sort_unstable(); streams.dedup();
    let base_st = 16 + threads.len() as u64;
    let st_index: HashMap<u32, u64> = streams.iter().enumerate().map(|(i, &x)| (x, base_st + i as u64)).collect();
    let st_uuid = |x: u32| st_index[&x];
    for &x in &streams { descs.push(track(st_uuid(x), &format!("Stream {x}"), Some(GPU))); }
    let counters = ["sm_clock_mhz", "mem_clock_mhz", "power_w", "temp_c", "util_gpu", "util_mem"];
    let base_ct = base_st + streams.len() as u64;
    let ct_uuid = |i: usize| base_ct + i as u64;
    if !s.device.is_empty() {
        for (i, c) in counters.iter().enumerate() { let mut d = track(ct_uuid(i), c, Some(DEV)); d.msg(8, pb()); descs.push(d); }
    }
    let (steps_t, idle_t) = (5u64, 6u64);
    descs.push(track(steps_t, "steps", Some(ANA)));
    descs.push(track(idle_t, "GPU idle (critical path)", Some(ANA)));
    for d in descs { let mut p = pb(); p.u64(P_SEQ_ID, SEQ).msg(P_TRACK_DESC, d); packet(&mut out, p); }
    // events
    let mut ev: Vec<Ev> = Vec::with_capacity(s.gpu.len() * 2 + s.cpu.len());
    let slice = |ev: &mut Vec<Ev>, a: u64, z: u64, track: u64, name: String, cat: &'static str, flow: Option<u64>, tflow: Option<u64>, args: Vec<(&'static str, Arg)>| {
        let z = z.max(a + 1);
        ev.push(Ev { ts: a, ty: T_BEGIN, track, name: name.clone(), cat, flow, tflow, value: 0.0, args, other: z });
        ev.push(Ev { ts: z, ty: T_END, track, name, cat, flow: None, tflow: None, value: 0.0, args: vec![], other: a });
    };
    // device work: clamp overlaps on a stream (clock skew) so slices nest
    let mut dev: Vec<&fta_prof_model::GpuEvent> = s.gpu.iter().filter(|e| e.kind.is_device_work()).collect();
    dev.sort_by_key(|e| (e.stream, e.start_ns));
    for (i, e) in dev.iter().enumerate() {
        let mut z = e.end_ns;
        if let Some(n) = dev.get(i + 1) { if n.stream == e.stream && n.start_ns < z { z = n.start_ns; } }
        let mut args = vec![("corr_id", Arg::U(e.corr_id as u64))];
        match &e.kind {
            GpuEventKind::Kernel { grid, block, regs, smem_dyn, .. } => { args.push(("grid", Arg::S(format!("{grid:?}")))); args.push(("block", Arg::S(format!("{block:?}")))); args.push(("regs", Arg::U(*regs as u64))); args.push(("smem_dyn", Arg::U(*smem_dyn as u64))); }
            GpuEventKind::Memcpy { bytes, .. } | GpuEventKind::Memset { bytes } => args.push(("bytes", Arg::U(*bytes))),
            _ => {}
        }
        slice(&mut ev, e.start_ns, z, st_uuid(e.stream), e.kind.name(), e.kind.category(), None, (e.corr_id != 0).then_some(e.corr_id as u64), args);
    }
    for e in s.gpu.iter().filter(|e| !e.kind.is_device_work()) {
        let flow = (e.corr_id != 0 && matches!(e.kind, GpuEventKind::Api { .. })).then_some(e.corr_id as u64);
        slice(&mut ev, e.start_ns, e.end_ns, th_uuid(e.thread.unwrap_or(0)), e.kind.name(), e.kind.category(), flow, None, vec![]);
    }
    for c in &s.cpu {
        let name = c.stack.last().map(|f| f.func.clone()).unwrap_or_else(|| "sample".into());
        let state = match &c.state { CpuState::Running => "Running".to_string(), CpuState::Ready => "Ready".into(), CpuState::Waiting { reason } => format!("Waiting:{reason}") };
        let stack = c.stack.iter().rev().take(6).map(|f| format!("{}!{}", f.module, f.func)).collect::<Vec<_>>().join(" <- ");
        ev.push(Ev { ts: c.ts_ns, ty: T_INSTANT, track: th_uuid(c.thread), name, cat: "cpu", flow: None, tflow: None, value: 0.0, args: vec![("state", Arg::S(state)), ("stack", Arg::S(stack))], other: 0 });
    }
    for d in &s.device {
        let vals = [d.sm_clock_mhz as f64, d.mem_clock_mhz as f64, d.power_w, d.temp_c as f64, d.util_gpu as f64, d.util_mem as f64];
        for (i, v) in vals.into_iter().enumerate() { ev.push(Ev { ts: d.ts_ns, ty: T_COUNTER, track: ct_uuid(i), name: String::new(), cat: "counter", flow: None, tflow: None, value: v, args: vec![], other: 0 }); }
    }
    for (i, r) in b.analysis.steps.ranges.iter().enumerate() { slice(&mut ev, r.0, r.1, steps_t, format!("step {i}"), "step", None, None, vec![]); }
    for g in &b.analysis.idle_gaps {
        let host = g.host.iter().map(|h| format!("t{} {} {}", h.thread, h.state, h.top)).collect::<Vec<_>>().join(" | ");
        slice(&mut ev, g.start_ns, g.start_ns + g.dur_ns, idle_t, "GPU idle".into(), "idle", None, None, vec![("prev_api", Arg::S(g.prev_api.clone().unwrap_or_default())), ("host", Arg::S(host))]);
    }
    // order: ends before counters before begins at equal times; outer begins first, inner ends first
    ev.sort_by(|a, b| {
        let k = |e: &Ev| match e.ty { T_END => 0u8, T_COUNTER => 1, T_BEGIN => 2, _ => 3 };
        a.ts.cmp(&b.ts).then(k(a).cmp(&k(b))).then_with(|| match a.ty { T_BEGIN => b.other.cmp(&a.other), T_END => b.other.cmp(&a.other), _ => std::cmp::Ordering::Equal })
    });
    let (mut names, mut cats, mut anames) = (Interner::default(), Interner::default(), Interner::default());
    let mut last = t0;
    for e in ev {
        let ts = e.ts.max(last);
        let mut te = pb();
        te.u64(E_TYPE, e.ty).u64(E_TRACK, e.track);
        if e.ty != T_COUNTER && e.ty != T_END {
            te.u64(E_CAT_IIDS, cats.iid(e.cat));
            te.u64(E_NAME_IID, names.iid(&e.name));
        }
        if e.ty == T_COUNTER { te.f64(E_DCOUNTER, e.value); }
        for (k, v) in &e.args {
            let mut d = pb();
            d.u64(1, anames.iid(k));
            match v { Arg::U(x) => { d.u64(3, *x); } Arg::S(x) => { d.str(6, x); } }
            te.msg(E_DEBUG, d);
        }
        if let Some(f) = e.flow { te.fixed64(E_FLOW, f); }
        if let Some(f) = e.tflow { te.fixed64(E_TFLOW, f); }
        let mut p = pb();
        p.u64(P_TIMESTAMP, ts - last).u64(P_SEQ_ID, SEQ).u64(P_SEQ_FLAGS, SEQ_NEEDS);
        if !names.fresh.is_empty() || !cats.fresh.is_empty() || !anames.fresh.is_empty() {
            let mut idata = pb();
            for (i, n) in cats.fresh.drain(..) { let mut m = pb(); m.u64(1, i).str(2, &n); idata.msg(1, m); }
            for (i, n) in names.fresh.drain(..) { let mut m = pb(); m.u64(1, i).str(2, &n); idata.msg(2, m); }
            for (i, n) in anames.fresh.drain(..) { let mut m = pb(); m.u64(1, i).str(2, &n); idata.msg(3, m); }
            p.msg(P_INTERNED, idata);
        }
        p.msg(P_TRACK_EVENT, te);
        packet(&mut out, p);
        last = ts;
    }
    out.0
}

/// Minimal protobuf reader (tests / self-check): (field, wire type, varint-or-fixed value, bytes).
pub fn fields(mut b: &[u8]) -> Result<Vec<(u32, u8, u64, Vec<u8>)>, String> {
    fn var(b: &mut &[u8]) -> Result<u64, String> {
        let (mut v, mut s) = (0u64, 0);
        loop {
            let (&x, rest) = b.split_first().ok_or("truncated varint")?;
            *b = rest;
            v |= ((x & 0x7f) as u64) << s;
            if x < 0x80 { return Ok(v); }
            s += 7;
            if s > 63 { return Err("varint too long".into()); }
        }
    }
    let mut out = vec![];
    while !b.is_empty() {
        let k = var(&mut b)?;
        let (f, wt) = ((k >> 3) as u32, (k & 7) as u8);
        match wt {
            0 => { let v = var(&mut b)?; out.push((f, 0, v, vec![])); }
            1 => { if b.len() < 8 { return Err("truncated fixed64".into()); } out.push((f, 1, u64::from_le_bytes(b[..8].try_into().unwrap()), vec![])); b = &b[8..]; }
            2 => { let l = var(&mut b)? as usize; if b.len() < l { return Err("truncated bytes".into()); } out.push((f, 2, l as u64, b[..l].to_vec())); b = &b[l..]; }
            5 => { if b.len() < 4 { return Err("truncated fixed32".into()); } out.push((f, 5, u32::from_le_bytes(b[..4].try_into().unwrap()) as u64, vec![])); b = &b[4..]; }
            _ => return Err(format!("bad wire type {wt}")),
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use fta_prof_model::*;
    #[test]
    fn varint_and_roundtrip() {
        let mut p = Pb::default();
        p.varint(300);
        assert_eq!(p.0, vec![0xAC, 0x02]);
        let mut s = Session::default();
        s.meta.gpu_name = "RTX".into();
        for i in 0..100u64 {
            let t = 1_000_000 + i * 10_000;
            s.gpu.push(GpuEvent { kind: GpuEventKind::Api { name: "cudaLaunchKernel".into() }, start_ns: t, end_ns: t + 2_000, corr_id: i as u32 + 1, thread: Some(9), ..Default::default() });
            s.gpu.push(GpuEvent { kind: GpuEventKind::Kernel { name: "k".into(), grid: [1; 3], block: [32, 1, 1], smem_dyn: 0, regs: 8, graph_node: None }, start_ns: t + 3_000, end_ns: t + 8_000, stream: 7, corr_id: i as u32 + 1, ..Default::default() });
        }
        s.cpu.push(CpuSample { ts_ns: 1_000_500, thread: 9, state: CpuState::Running, stack: vec![Frame { func: "main".into(), ..Default::default() }] });
        s.device.push(DeviceSample { ts_ns: 1_000_000, sm_clock_mhz: 2500, ..Default::default() });
        let b = crate::finalize(s, &crate::analyze::Cfg::for_gpu(""), None, Default::default());
        let bytes = encode(&b);
        let pk = fields(&bytes).unwrap();
        assert!(pk.iter().all(|f| f.0 == 1 && f.1 == 2));
        let mut ts = 1_000_000u64; // BOOTTIME anchor = t0
        let (mut begins, mut ends, mut names, mut flows, mut tflows) = (0, 0, std::collections::HashSet::new(), 0, 0);
        let mut first_flags = None;
        for (_, _, _, body) in &pk {
            let f = fields(body).unwrap();
            if first_flags.is_none() { first_flags = f.iter().find(|x| x.0 == P_SEQ_FLAGS).map(|x| x.2); }
            if let Some(i) = f.iter().find(|x| x.0 == P_INTERNED) {
                for (fid, _, _, m) in fields(&i.3).unwrap() { if fid == 2 { names.insert(String::from_utf8(fields(&m).unwrap()[1].3.clone()).unwrap()); } }
            }
            if let Some(te) = f.iter().find(|x| x.0 == P_TRACK_EVENT) {
                ts += f.iter().find(|x| x.0 == P_TIMESTAMP).unwrap().2;
                let tf = fields(&te.3).unwrap();
                match tf.iter().find(|x| x.0 == E_TYPE).unwrap().2 { T_BEGIN => begins += 1, T_END => ends += 1, _ => {} }
                flows += tf.iter().filter(|x| x.0 == E_FLOW).count();
                tflows += tf.iter().filter(|x| x.0 == E_TFLOW).count();
            }
        }
        assert_eq!(first_flags, Some(SEQ_CLEARED));
        assert_eq!(begins, ends);
        assert!(begins >= 200);
        assert_eq!((flows, tflows), (100, 100));
        assert!(names.contains("cudaLaunchKernel") && names.contains("k") && names.contains("main"));
        // deltas sum back to the last event time (last kernel end or last step end)
        assert!(ts >= 1_000_000 + 99 * 10_000 + 8_000, "{ts}");
        // interned names + delta timestamps: several times smaller than the Chrome JSON of the same bundle
        let js = serde_json::to_vec(&crate::output::chrome_trace(&b)).unwrap().len();
        assert!(bytes.len() * 2 < js, "perfetto {} B vs chrome json {js} B", bytes.len());
    }
}
