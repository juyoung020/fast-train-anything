use crate::analyze::{finding, in_steps, intersect, is_comm, step_index, union, Ctx, IdleGap};
use fta_prof_model::*;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};

fn api_name<'a>(e: &'a GpuEvent) -> Option<&'a str> { if let GpuEventKind::Api { name } = &e.kind { Some(name.as_str()) } else { None } }
fn is_launch(n: &str) -> bool { n.starts_with("cudaLaunchKernel") || n.starts_with("cuLaunchKernel") || n.starts_with("cudaLaunchCooperativeKernel") }
fn union_ns(sp: &mut [(u64, u64)]) -> u64 {
    sp.sort_unstable();
    let (mut total, mut cur) = (0u64, None::<(u64, u64)>);
    for &(a, b) in sp.iter() {
        cur = match cur {
            Some((s, e)) if a <= e => Some((s, e.max(b))),
            Some((s, e)) => { total += e - s; Some((a, b)) }
            None => Some((a, b)),
        };
    }
    total + cur.map(|(s, e)| e.saturating_sub(s)).unwrap_or(0)
}
fn is_graph_launch(n: &str) -> bool { n.starts_with("cudaGraphLaunch") || n.starts_with("cuGraphLaunch") }
fn is_graph_build(n: &str) -> bool {
    n.starts_with("cudaGraphInstantiate") || n.starts_with("cuGraphInstantiate") || n.starts_with("cudaStreamBeginCapture") || n.starts_with("cudaStreamEndCapture") || n.starts_with("cuStreamBeginCapture") || n.starts_with("cuStreamEndCapture")
}

pub fn r_comm(cx: &Ctx, _: &[IdleGap]) -> Vec<Finding> {
    let comm = union(cx.s.gpu.iter().filter(|e| is_comm(e)).map(|e| (e.start_ns, e.end_ns)).collect());
    if comm.is_empty() { return vec![]; }
    let comp = union(cx.s.gpu.iter().filter(|e| matches!(&e.kind, GpuEventKind::Kernel { .. }) && !is_comm(e)).map(|e| (e.start_ns, e.end_ns)).collect());
    let total: u64 = comm.iter().map(|x| in_steps(&cx.steps, x.0, x.1)).sum();
    let hidden: u64 = intersect(&comm, &comp).iter().map(|x| in_steps(&cx.steps, x.0, x.1)).sum();
    let exposed = total.saturating_sub(hidden);
    let sev = exposed as f64 / cx.w();
    if sev < 0.05 { return vec![]; }
    let mut names: BTreeMap<String, u64> = BTreeMap::new();
    for e in cx.s.gpu.iter().filter(|e| is_comm(e)) { *names.entry(e.kind.name().chars().take(60).collect()).or_default() += e.dur_ns(); }
    let top = names.iter().max_by_key(|x| x.1).map(|x| x.0.clone()).unwrap_or_default();
    vec![finding("comm-exposed", sev, format!("communication {top}"), format!("communication {:.1}% of step time, {:.1}% overlapped with compute, {:.1}% exposed", 100.0 * total as f64 / cx.w(), 100.0 * hidden as f64 / cx.w(), sev * 100.0))]
}

pub fn r_graph(cx: &Ctx, _: &[IdleGap]) -> Vec<Finding> {
    if cx.steps.count < 2 { return vec![]; }
    let (mut launches, mut launch_ns, mut graph_launches) = (0u64, 0u64, 0u64);
    for e in &cx.s.gpu {
        let Some(n) = api_name(e) else { continue };
        if step_index(&cx.steps, e.start_ns).is_none() { continue; }
        if is_launch(n) { launches += 1; launch_ns += e.dur_ns(); }
        if is_graph_launch(n) { graph_launches += 1; }
    }
    let per_step = launches as f64 / cx.steps.count as f64;
    if graph_launches > 0 || per_step < 8.0 { return vec![]; }
    let kern: Vec<&GpuEvent> = cx.s.gpu.iter().filter(|e| matches!(e.kind, GpuEventKind::Kernel { .. }) && step_index(&cx.steps, e.start_ns).is_some()).collect();
    let kern_ns: u64 = kern.iter().map(|e| e.dur_ns()).sum();
    let avg_k = kern_ns as f64 / kern.len().max(1) as f64;
    let avg_l = launch_ns as f64 / launches.max(1) as f64;
    let busy: u64 = cx.busy.iter().map(|b| in_steps(&cx.steps, b.0, b.1)).sum();
    let idle = (1.0 - busy as f64 / cx.w()).max(0.0);
    if avg_l < 0.5 * avg_k || idle < 0.05 { return vec![]; }
    let sev = idle.min(launch_ns as f64 / cx.w());
    if sev < 0.02 { return vec![]; }
    vec![finding("cuda-graph-candidate", sev, format!("{per_step:.0} kernel launches per step, no CUDA graph"),
        format!("avg launch API {:.2} us vs avg kernel {:.2} us; launch API {:.1}% of step time, GPU idle {:.1}%", avg_l / 1e3, avg_k / 1e3, 100.0 * launch_ns as f64 / cx.w(), idle * 100.0))]
}

pub fn r_reinst(cx: &Ctx, _: &[IdleGap]) -> Vec<Finding> {
    if cx.steps.count < 3 { return vec![]; }
    let mut per = vec![0u32; cx.steps.count];
    let mut ns = 0u64;
    for e in &cx.s.gpu {
        let Some(n) = api_name(e) else { continue };
        if !is_graph_build(n) { continue; }
        if let Some(i) = step_index(&cx.steps, e.start_ns) { per[i] += 1; ns += e.dur_ns(); }
    }
    let hit = per.iter().filter(|&&c| c > 0).count();
    if hit * 2 < cx.steps.count { return vec![]; }
    vec![finding("graph-reinstantiate", (ns as f64 / cx.w()).max(0.005), format!("graph capture/instantiate in {hit}/{} steps", cx.steps.count),
        format!("{:.1} us per step spent capturing/instantiating ({:.1}% of step time)", ns as f64 / 1e3 / cx.steps.count as f64, 100.0 * ns as f64 / cx.w()))]
}

fn mb(b: u64) -> String { format!("{:.1} MiB", b as f64 / 1048576.0) }

pub fn r_oom(cx: &Ctx, _: &[IdleGap]) -> Vec<Finding> {
    let Some(s) = cx.s.memory.snapshots.iter().find(|s| s.reason == "oom") else { return vec![] };
    let segs: Vec<String> = s.segments.iter().take(5).map(|g| format!("{} @0x{:x}", mb(g.bytes), g.addr)).collect();
    vec![finding("gpu-oom", 1.0, format!("allocation of {} failed", mb(s.requested)),
        format!("out of memory: request {} with {} live in {} segments (peak {}); largest: {}", mb(s.requested), mb(s.live_bytes), s.live_count, mb(s.peak_bytes), segs.join(", ")))]
}

pub fn r_alloc(cx: &Ctx, _: &[IdleGap]) -> Vec<Finding> {
    if cx.steps.count < 3 || cx.s.memory.events.is_empty() { return vec![]; }
    let mut per = vec![0u32; cx.steps.count];
    let mut apis: Vec<(u64, u64)> = vec![];
    for e in &cx.s.memory.events {
        if let Some(i) = step_index(&cx.steps, e.ts_ns) { per[i] += 1; let _ = &mut apis; }
    }
    let hit = per.iter().filter(|&&c| c > 0).count();
    if hit * 2 < cx.steps.count { return vec![]; }
    let ns: u64 = cx.s.gpu.iter().filter(|e| api_name(e).is_some_and(|n| n.contains("Malloc") || n.contains("Free") || n.starts_with("cuMemAlloc") || n.starts_with("cuMemFree")) && step_index(&cx.steps, e.start_ns).is_some()).map(|e| e.dur_ns()).sum();
    vec![finding("alloc-in-step", (ns as f64 / cx.w()).max(0.005), format!("device alloc/free in {hit}/{} steps", cx.steps.count),
        format!("{} alloc/free events inside steps, {:.1} us in allocation APIs ({:.1}% of step time)", per.iter().sum::<u32>(), ns as f64 / 1e3, 100.0 * ns as f64 / cx.w()))]
}


#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct GraphSummary {
    pub graphs: usize,
    pub captured: usize,
    pub nodes: usize,
    pub execs: usize,
    pub launches: usize,
    pub avg_launch_api_us: f64,
    pub avg_span_us: f64,
    pub avg_kernels_per_launch: f64,
        pub eager_launches_per_step: f64,
}

pub fn graph_summary(s: &Session, steps: usize) -> Option<GraphSummary> {
    let g = &s.graphs;
    let eager = s.gpu.iter().filter(|e| api_name(e).is_some_and(is_launch)).count();
    if g.graphs.is_empty() && g.launches.is_empty() { return None; }
    let l = &g.launches;
    let n = l.len().max(1) as f64;
    let traced: Vec<&GraphLaunch> = l.iter().filter(|x| x.end_ns > x.start_ns).collect();
    Some(GraphSummary {
        graphs: g.graphs.len(), captured: g.graphs.iter().filter(|x| x.captured).count(), nodes: g.graphs.iter().map(|x| x.nodes.len()).sum(),
        execs: g.graphs.iter().map(|x| x.execs.len()).sum(), launches: l.len(),
        avg_launch_api_us: l.iter().map(|x| x.api_end_ns.saturating_sub(x.api_start_ns)).sum::<u64>() as f64 / n / 1e3,
        avg_span_us: traced.iter().map(|x| x.end_ns - x.start_ns).sum::<u64>() as f64 / traced.len().max(1) as f64 / 1e3,
        avg_kernels_per_launch: l.iter().map(|x| x.kernels as f64).sum::<f64>() / n,
        eager_launches_per_step: eager as f64 / steps.max(1) as f64,
    })
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct OpRow {
    pub name: String,
    pub calls: u64,
    pub host_us: f64,
        pub gpu_us: f64,
    pub kernels: u64,
    pub top_kernel: String,
    pub shapes: String,
    pub at: String,
}

pub fn op_table(s: &Session, max: usize) -> Vec<OpRow> {
    if s.ops.is_empty() { return vec![]; }
    let mut dev: HashMap<u32, Vec<&GpuEvent>> = HashMap::new();
    for e in s.gpu.iter().filter(|e| e.kind.is_device_work() && e.corr_id != 0) { dev.entry(e.corr_id).or_default().push(e); }
    let mut rows: BTreeMap<String, (OpRow, BTreeMap<String, u64>)> = BTreeMap::new();
    for o in &s.ops {
        let (r, ks) = rows.entry(o.name.clone()).or_insert_with(|| (OpRow { name: o.name.clone(), ..Default::default() }, BTreeMap::new()));
        r.calls += 1;
        r.host_us += o.end_ns.saturating_sub(o.start_ns) as f64 / 1e3;
        for c in &o.corr_ids {
            for e in dev.get(c).into_iter().flatten() {
                r.gpu_us += e.dur_ns() as f64 / 1e3;
                if matches!(e.kind, GpuEventKind::Kernel { .. }) { r.kernels += 1; *ks.entry(e.kind.name()).or_default() += e.dur_ns(); }
            }
        }
        if r.shapes.is_empty() && !o.shapes.is_empty() { r.shapes = o.shapes.iter().map(|t| format!("{}{:?}", t.dtype, t.dims)).collect::<Vec<_>>().join(", "); }
        if r.at.is_empty() { if let Some(f) = o.stack.last() { r.at = format!("{} ({}:{})", f.func, f.file.as_deref().unwrap_or("?"), f.line.unwrap_or(0)); } }
    }
    let mut v: Vec<OpRow> = rows.into_values().map(|(mut r, ks)| { r.top_kernel = ks.into_iter().max_by_key(|x| x.1).map(|x| x.0).unwrap_or_default(); r }).collect();
    v.sort_by(|a, b| b.gpu_us.partial_cmp(&a.gpu_us).unwrap().then(b.host_us.partial_cmp(&a.host_us).unwrap()));
    v.truncate(max);
    v
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RegionRow {
    pub kernel: String,
    pub region: String,
    pub count: u64,
    pub mean_us: f64,
    pub p50_us: f64,
    pub p99_us: f64,
        pub pct_of_kernel: f64,
        pub sm_imbalance: f64,
        pub inside_kernel_pct: f64,
}

pub fn region_table(s: &Session) -> Vec<RegionRow> {
    if s.regions.is_empty() { return vec![]; }
    let mut ks: Vec<(u64, u64, &str)> = s.gpu.iter().filter_map(|e| match &e.kind { GpuEventKind::Kernel { name, .. } => Some((e.start_ns, e.end_ns, name.as_str())), _ => None }).collect();
    ks.sort_unstable();
    let slack = s.clock.gpu_uncert_ns.unwrap_or(0.0) as u64 + 1_000;
    let containing = |r: &RegionEvent| -> Vec<&str> {
        let i = ks.partition_point(|k| k.0 <= r.start_ns + slack);
        ks[..i].iter().rev().take(256).filter(|k| r.start_ns + slack >= k.0 && r.end_ns <= k.1 + slack).map(|k| k.2).collect()
    };
    let mut hits: BTreeMap<&str, Vec<(&RegionEvent, Vec<&str>)>> = BTreeMap::new();
    for r in &s.regions { hits.entry(r.region.as_str()).or_default().push((r, containing(r))); }
    let mut by: BTreeMap<(String, String), Vec<(&RegionEvent, bool)>> = BTreeMap::new();
    for (region, v) in hits {
        let mut votes: HashMap<&str, usize> = HashMap::new();
        for (_, c) in &v { let mut seen: Vec<&str> = c.clone(); seen.sort_unstable(); seen.dedup(); for n in seen { *votes.entry(n).or_default() += 1; } }
        let owner = votes.into_iter().max_by_key(|(n, c)| (*c, std::cmp::Reverse(*n))).map(|x| x.0);
        for (r, c) in v {
            let inside = owner.is_some_and(|o| c.contains(&o));
            by.entry((owner.unwrap_or("?").to_string(), region.to_string())).or_default().push((r, inside));
        }
    }
    let mut rows: Vec<RegionRow> = by.into_iter().map(|((kernel, region), v)| {
        let mut d: Vec<u64> = v.iter().map(|x| x.0.end_ns.saturating_sub(x.0.start_ns)).collect();
        d.sort_unstable();
        let mean = d.iter().sum::<u64>() as f64 / d.len() as f64;
        let (t0, t1) = (v.iter().map(|x| x.0.start_ns).min().unwrap_or(0), v.iter().map(|x| x.0.end_ns).max().unwrap_or(0));
        let kd: Vec<u64> = ks.iter().filter(|k| k.2 == kernel && k.1 + slack >= t0 && k.0 <= t1 + slack).map(|k| k.1 - k.0).collect();
        let kmean = kd.iter().sum::<u64>() / kd.len().max(1) as u64;
        let starts: Vec<u64> = ks.iter().filter(|k| k.2 == kernel).map(|k| k.0).collect();
        let mut spans: HashMap<(usize, u32), Vec<(u64, u64)>> = HashMap::new();
        for x in v.iter().filter(|x| x.1) { spans.entry((starts.partition_point(|&t| t <= x.0.start_ns / 2 + x.0.end_ns / 2), x.0.block)).or_default().push((x.0.start_ns, x.0.end_ns)); }
        let mut wall: HashMap<usize, u64> = HashMap::new();
        for ((l, _), sp) in spans.iter_mut() { let w = wall.entry(*l).or_default(); *w = (*w).max(union_ns(sp)); }
        let run_ns = kmean * wall.len() as u64;
        let total_ns: u64 = wall.values().sum();
        let mut sm: HashMap<u32, u64> = HashMap::new();
        for x in &v { *sm.entry(x.0.sm).or_default() += x.0.end_ns.saturating_sub(x.0.start_ns); }
        let (lo, hi) = (sm.values().min().copied().unwrap_or(0), sm.values().max().copied().unwrap_or(0));
        RegionRow { kernel, region, count: v.len() as u64, mean_us: mean / 1e3, p50_us: d[d.len() / 2] as f64 / 1e3, p99_us: d[(d.len() * 99 / 100).min(d.len() - 1)] as f64 / 1e3,
            pct_of_kernel: if run_ns > 0 { 100.0 * total_ns as f64 / run_ns as f64 } else { 0.0 }, sm_imbalance: if lo > 0 { hi as f64 / lo as f64 } else { 0.0 },
            inside_kernel_pct: 100.0 * v.iter().filter(|x| x.1).count() as f64 / v.len() as f64 }
    }).collect();
    rows.sort_by(|a, b| b.pct_of_kernel.total_cmp(&a.pct_of_kernel));
    rows
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct ZoneRow { pub name: String, pub calls: u64, pub total_us: f64, pub self_us: f64, pub mean_us: f64 }

pub fn zone_table(s: &Session, max: usize) -> Vec<ZoneRow> {
    let mut m: BTreeMap<&str, ZoneRow> = BTreeMap::new();
    for z in &s.zones {
        let d = z.end_ns.saturating_sub(z.start_ns);
        let r = m.entry(&z.name).or_insert_with(|| ZoneRow { name: z.name.clone(), ..Default::default() });
        r.calls += 1; r.total_us += d as f64 / 1e3; r.self_us += d as f64 / 1e3;
    }
    let mut by_t: HashMap<u64, Vec<&Zone>> = HashMap::new();
    for z in &s.zones { by_t.entry(z.thread).or_default().push(z); }
    for v in by_t.values_mut() {
        v.sort_by_key(|z| (z.start_ns, z.depth));
        let mut st: Vec<&Zone> = vec![];
        for z in v.iter() {
            while st.last().is_some_and(|p| p.end_ns <= z.start_ns || p.depth >= z.depth) { st.pop(); }
            if let Some(p) = st.last() { if let Some(r) = m.get_mut(p.name.as_str()) { r.self_us -= z.end_ns.saturating_sub(z.start_ns) as f64 / 1e3; } }
            st.push(z);
        }
    }
    let mut v: Vec<ZoneRow> = m.into_values().map(|mut r| { r.mean_us = r.total_us / r.calls.max(1) as f64; r }).collect();
    v.sort_by(|a, b| b.total_us.partial_cmp(&a.total_us).unwrap());
    v.truncate(max);
    v
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct MemSummary { pub allocs: u64, pub frees: u64, pub failed: u64, pub peak_live_bytes: u64, pub snapshots: Vec<String> }

pub fn mem_summary(s: &Session) -> Option<MemSummary> {
    let m = &s.memory;
    if m.events.is_empty() && m.snapshots.is_empty() { return None; }
    Some(MemSummary {
        allocs: m.events.iter().filter(|e| e.op == MemOp::Alloc).count() as u64,
        frees: m.events.iter().filter(|e| e.op == MemOp::Free).count() as u64,
        failed: m.events.iter().filter(|e| e.op == MemOp::Failed).count() as u64,
        peak_live_bytes: m.snapshots.iter().map(|x| x.peak_bytes).max().unwrap_or(0),
        snapshots: m.snapshots.iter().map(|x| format!("{}: {} live in {} segments{}", x.reason, mb(x.live_bytes), x.live_count, if x.requested > 0 { format!(", request {}", mb(x.requested)) } else { String::new() })).collect(),
    })
}

#[cfg(test)]
mod tests {
    #[test]
    fn region_time_counts_overlapping_warps_once() {
        let mut sp = vec![(0, 100), (10, 60), (50, 120), (200, 250)];
        assert_eq!(super::union_ns(&mut sp), 170);
        assert_eq!(super::union_ns(&mut []), 0);
    }
}
