//! RawRec → fta-prof-model conversion (runs in the CLI, not on the hot path).
use crate::format::{kind, Decoded, RawRec};
use fta_prof_model::*;
use std::collections::HashMap;

pub fn memcpy_kind(k: u8) -> &'static str {
    match k { 1 => "HtoD", 2 => "DtoH", 3 => "HtoA", 4 => "AtoH", 5 => "AtoA", 6 => "AtoD", 7 => "DtoA", 8 => "DtoD", 9 => "HtoH", 10 => "PtoP", _ => "Unknown" }
}
pub fn mem_kind(k: u8) -> &'static str {
    match k { 1 => "pageable", 2 => "pinned", 3 => "device", 4 => "array", 5 => "managed", 6 => "device_static", 7 => "managed_static", _ => "unknown" }
}
pub fn sync_kind(k: u8) -> &'static str {
    match k { 1 => "EventSynchronize", 2 => "StreamWaitEvent", 3 => "StreamSynchronize", 4 => "ContextSynchronize", _ => "Unknown" }
}

/// Memcpy kind label: e.g. "HtoD pageable", "DtoH pinned", "DtoD".
pub fn memcpy_label(r: &RawRec) -> String {
    let base = memcpy_kind(r.sub);
    let host = match r.sub { 1 | 3 => Some(r.src), 2 | 4 => Some(r.dst), 9 => Some(r.src), _ => None };
    match host { Some(h) if h == 1 || h == 2 => format!("{base} {}", mem_kind(h)), _ => base.to_string() }
}

/// Demangle Itanium C++ names (CUDA kernels) in cu++filt style; input returned unchanged on failure.
pub fn demangle(name: &str) -> String { fta_prof_model::demangle::demangle(name) }

/// Plausible time range for device activity: the host API records' range (host clock, always valid)
/// widened by a slack. GPU work cannot start before the first API call that enqueued it and finishes
/// well before the trace is flushed.
#[derive(Debug, Clone, Copy)]
pub struct TsWindow { lo: u64, hi: u64 }
impl TsWindow {
    pub const SLACK_NS: u64 = 30_000_000_000;
    pub fn of(recs: &[RawRec]) -> Self {
        let (mut lo, mut hi) = (u64::MAX, 0u64);
        for r in recs.iter().filter(|r| matches!(r.kind, kind::RUNTIME | kind::DRIVER) && r.start != 0 && r.end >= r.start) {
            lo = lo.min(r.start); hi = hi.max(r.end);
        }
        if lo > hi { return TsWindow { lo: 0, hi: u64::MAX }; } // no API records: nothing to check against
        let span = hi - lo;
        let slack = Self::SLACK_NS.max(span);
        TsWindow { lo: lo.saturating_sub(slack), hi: hi.saturating_add(slack) }
    }
    pub fn contains(&self, r: &RawRec) -> bool { r.start >= self.lo && r.end <= self.hi }
}

/// Convert decoded records into the session. Kernels/memcpy are linked to the launching host
/// thread through the CUPTI correlation id of the runtime (preferred) or driver API record.
pub fn into_session(d: &Decoded, sink: &mut Session) {
    let recs = &d.recs;
    // correlation id -> host thread (runtime API wins over driver API)
    let mut corr_thread: HashMap<u32, u64> = HashMap::with_capacity(recs.len() / 2);
    for r in recs.iter().filter(|r| r.kind == kind::DRIVER) { corr_thread.insert(r.corr, r.y); }
    for r in recs.iter().filter(|r| r.kind == kind::RUNTIME) { corr_thread.insert(r.corr, r.y); }
    let mut demangled: HashMap<u32, String> = HashMap::new();
    let mut open_markers: HashMap<u64, &RawRec> = HashMap::new();
    let mut ov_ns = 0u64;
    sink.gpu.reserve(recs.len());
    let (mut tmin, mut tmax) = (u64::MAX, 0u64);
    let win = TsWindow::of(recs);
    let mut bad_ts = 0usize;
    for r in recs {
        let thread_of = |c: u32| if c != 0 { corr_thread.get(&c).copied() } else { None };
        let ev = |k: GpuEventKind, thread: Option<u64>| GpuEvent { kind: k, start_ns: r.start, end_ns: r.end.max(r.start), stream: r.stream, ctx: r.ctx, corr_id: r.corr, thread };
        // CUPTI reports start=0 for work whose timestamps were not captured (e.g. still in
        // flight when tracing was switched off); such records carry no timing information.
        if matches!(r.kind, kind::KERNEL | kind::MEMCPY | kind::MEMSET) && (r.start == 0 || r.end < r.start) { continue; }
        // Some device records carry a timestamp that is not a timestamp at all (observed: memcpy nodes
        // of CUDA graph launches, CUPTI 13.3 / Windows, start = end ~ 2.1e18 ns while the clock reads
        // ~4e13). One such record stretches every span/gap/step to 1e15 us, so drop them here.
        if matches!(r.kind, kind::KERNEL | kind::MEMCPY | kind::MEMSET | kind::SYNC) && !win.contains(r) { bad_ts += 1; continue; }
        let e = match r.kind {
            kind::KERNEL => {
                let name = demangled.entry(r.name).or_insert_with(|| demangle(d.str(r.name))).clone();
                ev(GpuEventKind::Kernel { name, grid: r.grid, block: r.block, smem_dyn: r.smem_dyn, regs: r.regs, graph_node: if r.x != 0 { Some(r.x) } else { None } }, thread_of(r.corr))
            }
            kind::MEMCPY => ev(GpuEventKind::Memcpy { kind: memcpy_label(r), bytes: r.x }, thread_of(r.corr)),
            kind::MEMSET => ev(GpuEventKind::Memset { bytes: r.x }, thread_of(r.corr)),
            kind::SYNC => ev(GpuEventKind::Sync { kind: sync_kind(r.sub).into() }, thread_of(r.corr)),
            kind::RUNTIME | kind::DRIVER => ev(GpuEventKind::Api { name: d.str(r.name).to_string() }, Some(r.y)),
            kind::OVERHEAD => { let n = d.str(r.name); if n.starts_with("cupti") || n.starts_with("activity_buffer") || n.starts_with("command_buffer") { ov_ns += r.end.saturating_sub(r.start); } ev(GpuEventKind::Overhead { kind: d.str(r.name).to_string() }, if r.y != 0 { Some(r.y) } else { None }) }
            kind::MARKER => {
                if r.sub & 2 != 0 { open_markers.insert(r.x, r); continue; }
                if r.sub & 4 != 0 {
                    let Some(s) = open_markers.remove(&r.x) else { continue };
                    GpuEvent { kind: GpuEventKind::Nvtx { name: d.str(s.name).to_string() }, start_ns: s.start, end_ns: r.start.max(s.start), stream: 0, ctx: 0, corr_id: 0, thread: Some(s.y) }
                } else {
                    GpuEvent { kind: GpuEventKind::Nvtx { name: d.str(r.name).to_string() }, start_ns: r.start, end_ns: r.start, stream: 0, ctx: 0, corr_id: 0, thread: Some(r.y) }
                }
            }
            kind::DEVICE => {
                if sink.meta.gpu_name.is_empty() { sink.meta.gpu_name = d.str(r.name).to_string(); sink.meta.sm = (r.grid[0], r.grid[1]); }
                if sink.meta.sm_count == 0 { sink.meta.sm_count = r.grid[2]; }
                continue;
            }
            _ => continue,
        };
        tmin = tmin.min(e.start_ns);
        tmax = tmax.max(e.end_ns);
        sink.gpu.push(e);
    }
    // unterminated NVTX ranges: close at end of trace
    for (_, s) in open_markers {
        sink.gpu.push(GpuEvent { kind: GpuEventKind::Nvtx { name: d.str(s.name).to_string() }, start_ns: s.start, end_ns: tmax.max(s.start), stream: 0, ctx: 0, corr_id: 0, thread: Some(s.y) });
    }
    sink.gpu.sort_by_key(|e| (e.start_ns, e.end_ns));
    if bad_ts > 0 { eprintln!("fta-gpu-trace: dropped {bad_ts} device records with timestamps outside the host API window"); }
    if let Some(h) = &d.header {
        if sink.meta.start_ns == 0 { sink.meta.start_ns = h.cupti_ts; }
        if sink.meta.cuda.is_empty() && h.cupti_version != 0 { sink.meta.cuda = format!("CUPTI API {}", h.cupti_version); }
    }
    if sink.meta.overhead_pct.is_none() && tmax > tmin && tmin != u64::MAX {
        sink.meta.overhead_pct = Some(100.0 * (ov_ns + d.stats.callback_ns) as f64 / (tmax - tmin) as f64);
    }
    extras_into_session(d, sink);
    // merge kernel totals into KernelStat (other collectors may already have entries with metrics)
    for t in sink.kernel_totals() {
        match sink.kernels.iter_mut().find(|k| k.name == t.name) {
            Some(k) => { k.calls = t.calls; k.total_ns = t.total_ns; }
            None => sink.kernels.push(KernelStat { ..t }),
        }
    }
}

/// Decode the op payload (see include/fta_ops.h): frames then tensor shapes. Lenient on truncation.
pub fn decode_op_payload(p: &[u8]) -> (Vec<Frame>, Vec<TensorShape>) {
    let mut o = 0usize;
    let rd = |o: &mut usize, n: usize| -> Option<&[u8]> { let s = p.get(*o..*o + n)?; *o += n; Some(s) };
    let u16_ = |o: &mut usize| -> Option<usize> { rd(o, 2).map(|b| u16::from_le_bytes([b[0], b[1]]) as usize) };
    let (mut frames, mut shapes) = (vec![], vec![]);
    let mut go = || -> Option<()> {
        let nf = u16_(&mut o)?;
        for _ in 0..nf {
            let fl = u16_(&mut o)?; let file = String::from_utf8_lossy(rd(&mut o, fl)?).into_owned();
            let nl = u16_(&mut o)?; let func = String::from_utf8_lossy(rd(&mut o, nl)?).into_owned();
            let line = u32::from_le_bytes(rd(&mut o, 4)?.try_into().ok()?);
            frames.push(Frame { module: String::new(), func, file: Some(file), line: Some(line), lang: Lang::Python });
        }
        let nt = u16_(&mut o)?;
        for _ in 0..nt {
            let dl = rd(&mut o, 1)?[0] as usize; let dtype = String::from_utf8_lossy(rd(&mut o, dl)?).into_owned();
            let nd = rd(&mut o, 1)?[0] as usize;
            let dims = (0..nd).map(|_| rd(&mut o, 8).map(|b| i64::from_le_bytes(b.try_into().unwrap()))).collect::<Option<Vec<_>>>()?;
            shapes.push(TensorShape { dtype, dims });
        }
        Some(())
    };
    let _ = go();
    (frames, shapes)
}

/// Encoder matching [`decode_op_payload`] (for Rust callers and tests).
pub fn encode_op_payload(frames: &[(&str, &str, u32)], shapes: &[(&str, &[i64])]) -> Vec<u8> {
    let mut v = Vec::new();
    v.extend_from_slice(&(frames.len() as u16).to_le_bytes());
    for (file, func, line) in frames {
        v.extend_from_slice(&(file.len() as u16).to_le_bytes()); v.extend_from_slice(file.as_bytes());
        v.extend_from_slice(&(func.len() as u16).to_le_bytes()); v.extend_from_slice(func.as_bytes());
        v.extend_from_slice(&line.to_le_bytes());
    }
    v.extend_from_slice(&(shapes.len() as u16).to_le_bytes());
    for (dt, dims) in shapes {
        v.push(dt.len() as u8); v.extend_from_slice(dt.as_bytes());
        v.push(dims.len() as u8);
        for x in *dims { v.extend_from_slice(&x.to_le_bytes()); }
    }
    v
}

fn extras_into_session(d: &Decoded, sink: &mut Session) {
    let recs = &d.recs;
    // ops <- external correlation
    let mut ext: HashMap<u64, Vec<u32>> = HashMap::new();
    for r in recs.iter().filter(|r| r.kind == kind::EXTCORR) { ext.entry(r.x).or_default().push(r.corr); }
    for o in &d.ops {
        let (stack, shapes) = decode_op_payload(&o.payload);
        let mut corr_ids = ext.get(&o.id).cloned().unwrap_or_default();
        corr_ids.sort_unstable(); corr_ids.dedup();
        sink.ops.push(OpEvent { id: o.id, name: o.name.clone(), thread: o.thread, start_ns: o.start, end_ns: o.end, stack, shapes, corr_ids });
    }
    sink.ops.sort_by_key(|o| o.start_ns);
    // graphs
    let captures: Vec<(u64, u64)> = sink.gpu.iter().filter_map(|e| match &e.kind { GpuEventKind::Api { name } if name.contains("BeginCapture") || name.contains("EndCapture") => Some((e.start_ns, e.end_ns)), _ => None }).collect();
    let mut cap_spans = vec![];
    { let mut it = captures.iter(); while let (Some(b), Some(e)) = (it.next(), it.next()) { cap_spans.push((b.0, e.1)); } }
    let mut graphs: std::collections::BTreeMap<u32, GraphInfo> = Default::default();
    let mut exec_graph: HashMap<u32, u32> = HashMap::new();
    for r in recs.iter().filter(|r| r.kind == kind::GRAPH) {
        let gid = r.y as u32;
        let g = graphs.entry(gid).or_insert_with(|| GraphInfo { id: gid, created_ns: r.start, ..Default::default() });
        match r.sub {
            1 => { g.created_ns = r.start; g.captured = cap_spans.iter().any(|c| c.0 <= r.start && r.start <= c.1); }
            2 => g.nodes.push(GraphNode { id: r.x, kind: crate::hooks::node_kind_name(r.src).into(), original: None }),
            3 => g.edges.push((r.end, r.x)),
            4 => { g.execs.push(r.x as u32); exec_graph.insert(r.x as u32, gid); }
            5 => g.cloned_from = Some(r.end as u32),
            6 => g.nodes.push(GraphNode { id: r.x, kind: crate::hooks::node_kind_name(r.src).into(), original: Some(r.end) }),
            _ => {}
        }
    }
    // a graph whose creation fell before the trace window: captured if any of its nodes was cloned from a captured graph is unknowable; keep flag as is
    sink.graphs.graphs = graphs.into_values().collect();
    let mut dev_by_corr: HashMap<u32, Vec<usize>> = HashMap::new();
    for (i, e) in sink.gpu.iter().enumerate() { if e.kind.is_device_work() && e.corr_id != 0 { dev_by_corr.entry(e.corr_id).or_default().push(i); } }
    let api_end: HashMap<u32, u64> = sink.gpu.iter().filter(|e| matches!(&e.kind, GpuEventKind::Api { name } if name.starts_with("cudaGraphLaunch") || name.starts_with("cuGraphLaunch"))).map(|e| (e.corr_id, e.end_ns)).collect();
    for r in recs.iter().filter(|r| r.kind == kind::GRAPH_LAUNCH) {
        let mut l = GraphLaunch { corr_id: r.corr, exec_id: r.x as u32, graph_id: exec_graph.get(&(r.x as u32)).copied().unwrap_or(0), thread: r.y, api_start_ns: r.start, api_end_ns: api_end.get(&r.corr).copied().unwrap_or(r.start), ..Default::default() };
        let (mut lo, mut hi) = (u64::MAX, 0);
        for &i in dev_by_corr.get(&r.corr).into_iter().flatten() {
            let e = &sink.gpu[i];
            lo = lo.min(e.start_ns); hi = hi.max(e.end_ns); l.stream = e.stream;
            if matches!(e.kind, GpuEventKind::Kernel { .. }) { l.kernels += 1 } else { l.memops += 1 }
        }
        if hi > 0 { l.start_ns = lo; l.end_ns = hi; }
        sink.graphs.launches.push(l);
    }
    // memory
    for r in recs.iter().filter(|r| r.kind == kind::MEM) {
        let op = match r.sub { 1 => MemOp::Alloc, 2 => MemOp::Free, _ => MemOp::Failed };
        sink.memory.events.push(MemEvent { ts_ns: r.start, op, addr: r.x, bytes: r.y, api: d.str(r.name).to_string(), corr_id: r.corr, thread: r.end });
    }
    for m in &d.memsnaps {
        let reason = match m.reason { 1 => "oom", 2 => "window-end", 3 => "request", _ => "unknown" }.to_string();
        sink.memory.snapshots.push(MemSnapshot { ts_ns: m.ts, reason, requested: m.requested, live_bytes: m.live_bytes, live_count: m.live_count, peak_bytes: m.peak,
            segments: m.segs.iter().take(64).map(|&(addr, bytes, alloc_ns)| MemSegment { addr, bytes, alloc_ns }).collect() });
    }
    // clocks: CUPTI vs host, TSC fit
    if !d.calib.is_empty() {
        let mut diff: Vec<f64> = d.calib.iter().map(|c| c.2 as f64 - c.1 as f64).collect();
        diff.sort_by(|a, b| a.partial_cmp(b).unwrap());
        sink.clock.cupti_minus_host_ns = Some(diff[diff.len() / 2]);
        if d.calib.len() >= 2 && sink.clock.tsc_hz == 0.0 {
            let pairs: Vec<fta_instr::clock::Pair> = d.calib.iter().map(|c| fta_instr::clock::Pair { tsc: c.0, ns: c.2, width: 0 }).collect();
            let f = fta_instr::clock::TscCal::fit(&pairs);
            sink.clock.tsc_hz = f.tsc_hz(); sink.clock.tsc_resid_ns = f.resid_ns; sink.clock.tsc_pairs = pairs.len() as u32;
        }
    }
}
