//! RawRec → fta-prof-model conversion (runs in the CLI, not on the hot path).
use crate::format::{kind, Decoded, RawRec};
use fta_prof_model::{GpuEvent, GpuEventKind, KernelStat, Session};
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

/// Demangle Itanium C++ names (CUDA kernels); returns the input unchanged on failure.
pub fn demangle(name: &str) -> String {
    if !name.starts_with("_Z") { return name.to_string(); }
    match cpp_demangle::Symbol::new(name) {
        Ok(s) => s.demangle(&cpp_demangle::DemangleOptions::default()).unwrap_or_else(|_| name.to_string()),
        Err(_) => name.to_string(),
    }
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
    for r in recs {
        let thread_of = |c: u32| if c != 0 { corr_thread.get(&c).copied() } else { None };
        let ev = |k: GpuEventKind, thread: Option<u64>| GpuEvent { kind: k, start_ns: r.start, end_ns: r.end.max(r.start), stream: r.stream, ctx: r.ctx, corr_id: r.corr, thread };
        // CUPTI reports start=0 for work whose timestamps were not captured (e.g. still in
        // flight when tracing was switched off); such records carry no timing information.
        if matches!(r.kind, kind::KERNEL | kind::MEMCPY | kind::MEMSET) && (r.start == 0 || r.end < r.start) { continue; }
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
    if let Some(h) = &d.header {
        if sink.meta.start_ns == 0 { sink.meta.start_ns = h.cupti_ts; }
        if sink.meta.cuda.is_empty() && h.cupti_version != 0 { sink.meta.cuda = format!("CUPTI API {}", h.cupti_version); }
    }
    if sink.meta.overhead_pct.is_none() && tmax > tmin && tmin != u64::MAX {
        sink.meta.overhead_pct = Some(100.0 * (ov_ns + d.stats.callback_ns) as f64 / (tmax - tmin) as f64);
    }
    // merge kernel totals into KernelStat (other collectors may already have entries with metrics)
    for t in sink.kernel_totals() {
        match sink.kernels.iter_mut().find(|k| k.name == t.name) {
            Some(k) => { k.calls = t.calls; k.total_ns = t.total_ns; }
            None => sink.kernels.push(KernelStat { ..t }),
        }
    }
}
