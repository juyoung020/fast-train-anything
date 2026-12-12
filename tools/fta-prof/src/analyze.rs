//! Analyzer: step detection, Finding rules, CPU+GPU critical path (idle gaps with host activity).
//! severity = fraction of step (iteration) time the problem costs or covers.
use crate::techniques;
use fta_prof_model::*;
use rayon::prelude::*;
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashMap};
use std::sync::OnceLock;

/// All finding rule ids; the one list lives in `techniques::RULES` (add new ids there).
pub const RULE_IDS: &[&str] = &techniques::RULE_IDS;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Cfg {
    pub sm_count: u32,
    pub peak_bw_gbs: f64,
    pub peak_tflops: f64,
    /// minimum GPU gap counted as idle
    pub min_gap_ns: u64,
}

/// Below this % of every ceiling a kernel is latency-bound.
pub const LATENCY_PCT: f64 = 40.0;

impl Cfg {
    /// Table defaults for the GPU, with the SM count from the trace when known.
    pub fn for_session(s: &Session) -> Cfg {
        let mut c = Cfg::for_gpu(&s.meta.gpu_name);
        if s.meta.sm_count > 0 { c.sm_count = s.meta.sm_count; }
        c
    }
    pub fn for_gpu(name: &str) -> Cfg {
        // (substring, SMs, DRAM GB/s, fp32 TFLOP/s). Override with CLI flags.
        const T: &[(&str, u32, f64, f64)] = &[
            ("5090", 170, 1792.0, 104.8), ("5080", 84, 960.0, 56.3), ("5070 Ti", 70, 896.0, 43.9), ("5070", 48, 672.0, 30.9),
            ("4090", 128, 1008.0, 82.6), ("4080", 76, 717.0, 48.7), ("3090", 82, 936.0, 35.6), ("H100", 132, 3350.0, 67.0), ("A100", 108, 2039.0, 19.5),
        ];
        let mut c = Cfg { sm_count: 70, peak_bw_gbs: 896.0, peak_tflops: 43.9, min_gap_ns: 5_000 };
        if let Some(t) = T.iter().find(|t| name.contains(t.0)) {
            c.sm_count = t.1;
            c.peak_bw_gbs = t.2;
            c.peak_tflops = t.3;
        }
        c
    }
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct HostActivity {
    pub thread: u64,
    pub state: String,
    pub top: String,
    pub samples: u64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct IdleGap {
    pub start_ns: u64,
    pub dur_ns: u64,
    /// last host API call that ended before the gap began (what released / preceded it)
    pub prev_api: Option<String>,
    /// host API calls overlapping the gap (longest first)
    pub apis_in_gap: Vec<String>,
    /// what host threads were doing during the gap (most samples first)
    pub host: Vec<HostActivity>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Steps {
    pub source: String,
    pub count: usize,
    pub median_ns: u64,
    pub window_ns: u64,
    pub ranges: Vec<(u64, u64)>,
    /// Indices of steps where the step time changes level (see `steady::change_points`).
    pub change_points: Vec<usize>,
}

/// Step-time breakdown (fractions of step time, summed over all steps).
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Breakdown {
    /// non-communication kernels
    pub compute_pct: f64,
    /// communication (NCCL/RCCL collectives, P2P copies)
    pub comm_pct: f64,
    /// communication hidden under compute
    pub comm_overlapped_pct: f64,
    /// communication with no compute running at the same time
    pub comm_exposed_pct: f64,
    pub copy_only_pct: f64,
    pub copy_overlapped_pct: f64,
    pub gpu_idle_pct: f64,
    pub host_sync_pct: f64,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct Analysis {
    pub steps: Steps,
    pub breakdown: Breakdown,
    pub gpu_busy_ns: u64,
    pub idle_gaps: Vec<IdleGap>,
    pub findings: Vec<Finding>,
    /// CPU+GPU dependency-DAG critical path over the measured steps (see `dag`).
    pub critical_path: Option<crate::dag::CriticalPath>,
    /// Hierarchical roofline points per kernel (see `roofline`).
    pub roofline: Vec<crate::roofline::RoofPoint>,
    pub graphs: Option<crate::rules2::GraphSummary>,
    pub ops: Vec<crate::rules2::OpRow>,
    pub regions: Vec<crate::rules2::RegionRow>,
    pub zones: Vec<crate::rules2::ZoneRow>,
    pub memory: Option<crate::rules2::MemSummary>,
}

fn re(cell: &'static OnceLock<Regex>, p: &str) -> &'static Regex {
    cell.get_or_init(|| Regex::new(p).unwrap())
}
fn lock_re() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"(?i)lock|mutex|futex|critical.?section|srw|take_gil|\bgil\b|semaphore|WaitForSingleObject|WaitForMultipleObjects|pthread_cond|condvar")
}
fn loader_re() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"(?i)dataloader|data_loader|_next_data|_get_data|_try_get_data|_get_batch|fetch_batch")
}
fn pyinterp_re() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"(?i)^(lib)?python3?\d*(\.dll|\.so|$)|_PyEval_|PyEval_EvalFrame|_PyObject_|PyObject_Call")
}
fn throttle_re() -> &'static Regex {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"(?i)power|thermal|slowdown|brake|reliab")
}

fn state_str(s: &CpuState) -> String {
    match s {
        CpuState::Running => "Running".into(),
        CpuState::Ready => "Ready".into(),
        CpuState::Waiting { reason } => format!("Waiting:{reason}"),
    }
}
fn top_str(c: &CpuSample) -> String {
    // model stack order is root .. leaf (fta-cpu-prof). Show the leaf plus the innermost Python frame.
    let leaf = c.stack.last();
    let py = c.stack.iter().rev().find(|f| f.lang == Lang::Python);
    match (leaf, py) {
        (Some(l), Some(p)) if l.lang != Lang::Python => format!("{}!{} <- {}", l.module, l.func, py_frame(p)),
        (Some(l), _) if l.lang == Lang::Python => py_frame(l),
        (Some(l), _) => format!("{}!{}", l.module, l.func),
        _ => "?".into(),
    }
}
fn py_frame(f: &Frame) -> String {
    match (&f.file, f.line) {
        (Some(file), Some(line)) => format!("{} ({}:{})", f.func, file.rsplit(['/', '\\']).next().unwrap_or(file), line),
        _ => f.func.clone(),
    }
}

fn is_sync_api(name: &str) -> bool {
    name.contains("Synchronize") || ((name.starts_with("cuda") || name.starts_with("cu")) && name.contains("Memcpy") && !name.contains("Async"))
}
fn norm(s: &str) -> String {
    s.chars().filter(|c| c.is_ascii_alphanumeric()).collect::<String>().to_ascii_lowercase()
}
fn is_h2d(kind: &str) -> bool {
    let k = norm(kind);
    k.contains("htod") || k.contains("h2d") || k.contains("hosttodevice")
}

/// Merge device-work intervals.
fn busy_intervals(s: &Session) -> Vec<(u64, u64)> {
    let mut v: Vec<(u64, u64)> = s.gpu.iter().filter(|e| e.kind.is_device_work() && e.end_ns > e.start_ns).map(|e| (e.start_ns, e.end_ns)).collect();
    v.par_sort_unstable();
    let mut out: Vec<(u64, u64)> = Vec::with_capacity(v.len());
    for (a, b) in v {
        match out.last_mut() {
            Some(l) if a <= l.1 => l.1 = l.1.max(b),
            _ => out.push((a, b)),
        }
    }
    out
}

pub fn detect_steps(s: &Session) -> Steps {
    let mut ranges: Vec<(u64, u64)> = vec![];
    let mut source = String::new();
    // 1) NVTX ranges
    let mut by: HashMap<&str, Vec<(u64, u64)>> = HashMap::new();
    for e in &s.gpu {
        if let GpuEventKind::Nvtx { name } = &e.kind {
            if e.end_ns > e.start_ns {
                by.entry(name.as_str()).or_default().push((e.start_ns, e.end_ns));
            }
        }
    }
    let pri = |n: &str| {
        let l = n.to_ascii_lowercase();
        (l.contains("step") || l.contains("iter") || l.contains("train") || l.contains("epoch")) as u8
    };
    if let Some((name, v)) = by.iter().filter(|(_, v)| v.len() >= 2).max_by_key(|(n, v)| (pri(n), v.len())) {
        ranges = v.clone();
        ranges.sort();
        source = format!("nvtx:{name}");
    }
    // 2) periodicity of the kernel sequence
    if ranges.is_empty() {
        let mut ks: Vec<(u64, u64, &str)> = s.gpu.iter().filter_map(|e| match &e.kind { GpuEventKind::Kernel { name, .. } => Some((e.start_ns, e.end_ns, name.as_str())), _ => None }).collect();
        ks.sort_unstable_by_key(|k| k.0);
        let mut ids: HashMap<&str, u32> = HashMap::new();
        let seq: Vec<u32> = ks.iter().map(|k| { let n = ids.len() as u32; *ids.entry(k.2).or_insert(n) }).collect();
        let n = seq.len().min(20_000);
        if n >= 4 {
            let maxp = (n / 2).min(4096);
            // a step's kernel sequence repeats exactly; inner loops (a rollout body repeated t_len times)
            // also repeat at their own short period, but break at every step boundary. 0.9 picked the
            // inner loop (a fraction of the step); demand a near-exact repeat so the whole step wins.
            let period = (1..=maxp).find(|&p| {
                let m = (0..n - p).filter(|&i| seq[i] == seq[i + p]).count();
                m as f64 >= 0.995 * (n - p) as f64
            });
            if let Some(p) = period {
                let mut i = 0;
                while i + p <= ks.len() {
                    let end = if i + p < ks.len() { ks[i + p].0 } else { ks[i..i + p].iter().map(|k| k.1).max().unwrap() };
                    ranges.push((ks[i].0, end));
                    i += p;
                }
                source = format!("kernel-period:{p}");
            }
        }
    }
    // 3) whole run
    if ranges.is_empty() {
        let lo = s.gpu.iter().map(|e| e.start_ns).chain(s.cpu.iter().map(|c| c.ts_ns)).min().unwrap_or(0);
        let hi = s.gpu.iter().map(|e| e.end_ns).chain(s.cpu.iter().map(|c| c.ts_ns)).max().unwrap_or(0);
        ranges.push((lo, hi.max(lo + 1)));
        source = "whole-run".into();
    }
    let durs: Vec<u64> = ranges.iter().map(|r| r.1 - r.0).collect();
    let change_points = crate::steady::change_points(&durs);
    let mut d = durs;
    d.sort_unstable();
    Steps { source, count: ranges.len(), median_ns: d[d.len() / 2], window_ns: d.iter().sum::<u64>().max(1), ranges, change_points }
}

pub(crate) fn in_steps(steps: &Steps, a: u64, b: u64) -> u64 {
    // overlap of [a,b) with step ranges (ranges sorted, non-overlapping in practice)
    let r = &steps.ranges;
    let i = r.partition_point(|x| x.1 <= a);
    let mut t = 0;
    for x in &r[i..] {
        if x.0 >= b { break; }
        t += b.min(x.1).saturating_sub(a.max(x.0));
    }
    t
}
pub(crate) fn step_index(steps: &Steps, t: u64) -> Option<usize> {
    let r = &steps.ranges;
    let i = r.partition_point(|x| x.1 <= t);
    (i < r.len() && r[i].0 <= t).then_some(i)
}

pub(crate) fn finding(id: &str, sev: f64, where_: String, evidence: String) -> Finding {
    Finding { id: id.into(), severity: (sev.clamp(0.0, 1.0) * 1e4).round() / 1e4, where_, evidence, techniques: techniques::for_rule(id), ..Default::default() }
}

fn metric(k: &KernelStat, keys: &[&str]) -> Option<f64> {
    keys.iter().find_map(|key| k.metrics.get(*key).copied())
}

pub struct Ctx<'a> {
    pub s: &'a Session,
    pub cfg: &'a Cfg,
    pub steps: Steps,
    pub busy: Vec<(u64, u64)>,
    pub cpu_sorted: Vec<usize>,
    pub apis: Vec<(u64, u64, &'a str, Option<u64>)>,
    pub kernels: Vec<KernelStat>,
    /// threads that run (>= 5% Running samples or any CUDA API call): idle pool threads are excluded from gap attribution
    pub active: std::collections::HashSet<u64>,
}

impl<'a> Ctx<'a> {
    pub fn new(s: &'a Session, cfg: &'a Cfg) -> Self {
        let steps = detect_steps(s);
        let busy = busy_intervals(s);
        let mut cpu_sorted: Vec<usize> = (0..s.cpu.len()).collect();
        cpu_sorted.sort_unstable_by_key(|&i| s.cpu[i].ts_ns);
        let mut apis: Vec<_> = s.gpu.iter().filter_map(|e| match &e.kind { GpuEventKind::Api { name } => Some((e.start_ns, e.end_ns, name.as_str(), e.thread)), _ => None }).collect();
        apis.sort_unstable_by_key(|a| a.0);
        let mut kernels = s.kernels.clone();
        let totals = s.kernel_totals();
        for t in totals {
            match kernels.iter_mut().find(|k| k.name == t.name) {
                Some(k) => {
                    if k.calls == 0 { k.calls = t.calls; }
                    if k.total_ns == 0 { k.total_ns = t.total_ns; }
                }
                None => kernels.push(t),
            }
        }
        kernels.sort_by(|a, b| b.total_ns.cmp(&a.total_ns));
        let mut run: HashMap<u64, (usize, usize)> = HashMap::new();
        for c in &s.cpu { let e = run.entry(c.thread).or_default(); e.1 += 1; if c.state == CpuState::Running { e.0 += 1; } }
        let mut active: std::collections::HashSet<u64> = run.into_iter().filter(|(_, (r, n))| *r * 20 >= *n && *r > 0).map(|(t, _)| t).collect();
        active.extend(apis.iter().filter_map(|a| a.3));
        Ctx { s, cfg, steps, busy, cpu_sorted, apis, kernels, active }
    }
    pub(crate) fn w(&self) -> f64 { self.steps.window_ns as f64 }
    fn share(&self, k: &KernelStat) -> f64 { (k.total_ns as f64 / self.w()).min(1.0) }
    fn cpu_in(&self, a: u64, b: u64) -> impl Iterator<Item = &CpuSample> {
        let lo = self.cpu_sorted.partition_point(|&i| self.s.cpu[i].ts_ns < a);
        let hi = self.cpu_sorted.partition_point(|&i| self.s.cpu[i].ts_ns < b);
        self.cpu_sorted[lo..hi].iter().map(|&i| &self.s.cpu[i])
    }
}

/// Idle gaps inside steps, longest first, with what the host was doing.
pub fn idle_gaps(cx: &Ctx) -> Vec<IdleGap> {
    let (lo, hi) = (cx.steps.ranges.first().map(|r| r.0).unwrap_or(0), cx.steps.ranges.last().map(|r| r.1).unwrap_or(0));
    let mut gaps: Vec<(u64, u64)> = vec![];
    let b = &cx.busy;
    if b.is_empty() { return vec![]; }
    // leading gap within window, inner gaps, trailing gap
    let mut prev_end = lo.max(b[0].0.min(lo));
    for &(s0, e0) in b {
        if s0 > prev_end { gaps.push((prev_end, s0)); }
        prev_end = prev_end.max(e0);
    }
    if hi > prev_end { gaps.push((prev_end, hi)); }
    let mut gaps: Vec<(u64, u64)> = gaps.into_iter().filter_map(|(a, z)| {
        let a = a.max(lo); let z = z.min(hi);
        (z > a && in_steps(&cx.steps, a, z) >= cx.cfg.min_gap_ns).then_some((a, z))
    }).collect();
    gaps.sort_unstable_by_key(|g| std::cmp::Reverse(g.1 - g.0));
    gaps.into_par_iter().map(|(a, z)| {
        let mut host: BTreeMap<(u64, String, String), u64> = BTreeMap::new();
        for c in cx.cpu_in(a, z).filter(|c| cx.active.contains(&c.thread)) { *host.entry((c.thread, state_str(&c.state), top_str(c))).or_default() += 1; }
        let mut host: Vec<HostActivity> = host.into_iter().map(|((thread, state, top), samples)| HostActivity { thread, state, top, samples }).collect();
        host.sort_by_key(|h| (h.state != "Running", std::cmp::Reverse(h.samples)));
        host.truncate(5);
        let i = cx.apis.partition_point(|x| x.0 < z);
        let mut ov: Vec<(u64, &str)> = cx.apis[..i].iter().rev().take(256).filter(|x| x.1 > a).map(|x| (z.min(x.1) - a.max(x.0), x.2)).collect();
        ov.sort_by_key(|o| std::cmp::Reverse(o.0));
        let mut apis_in_gap: Vec<String> = vec![];
        for (_, n) in ov { if !apis_in_gap.iter().any(|x| x == n) { apis_in_gap.push(n.to_string()); } if apis_in_gap.len() >= 3 { break; } }
        let prev_api = cx.apis[..cx.apis.partition_point(|x| x.0 < a)].iter().rev().find(|x| x.1 <= a).map(|x| x.2.to_string());
        IdleGap { start_ns: a, dur_ns: z - a, prev_api, apis_in_gap, host }
    }).collect()
}

fn describe_gap(g: &IdleGap) -> String {
    let mut s = format!("{:.1} us", g.dur_ns as f64 / 1e3);
    if let Some(p) = &g.prev_api { s += &format!(" after {p}"); }
    if !g.apis_in_gap.is_empty() { s += &format!("; host in {}", g.apis_in_gap.join(",")); }
    if let Some(h) = g.host.first() { s += &format!("; thread {} {} {}", h.thread, h.state, h.top); }
    s
}

type Rule = fn(&Ctx, &[IdleGap]) -> Vec<Finding>;

fn r_gpu_idle(cx: &Ctx, gaps: &[IdleGap]) -> Vec<Finding> {
    if cx.busy.is_empty() { return vec![]; }
    let idle: u64 = gaps.iter().map(|g| in_steps(&cx.steps, g.start_ns, g.start_ns + g.dur_ns)).sum();
    let sev = idle as f64 / cx.w();
    if sev < 0.05 { return vec![]; }
    // dominant host cause across gaps, weighted by gap time
    let mut cause: HashMap<String, u64> = HashMap::new();
    for g in gaps {
        let key = g.host.first().map(|h| format!("{} {}", h.state, h.top)).or_else(|| g.apis_in_gap.first().cloned()).or_else(|| g.prev_api.clone()).unwrap_or_else(|| "no host samples".into());
        *cause.entry(key).or_default() += g.dur_ns;
    }
    let top = cause.into_iter().max_by_key(|c| c.1).map(|c| c.0).unwrap_or_default();
    let ex: Vec<String> = gaps.iter().take(3).map(describe_gap).collect();
    vec![finding("gpu-idle", sev, format!("{} gaps in {} steps; main host cause: {top}", gaps.len(), cx.steps.count), format!("GPU idle {:.1}% of step time; longest: {}", sev * 100.0, ex.join(" | ")))]
}

fn r_host_sync(cx: &Ctx, _: &[IdleGap]) -> Vec<Finding> {
    if cx.steps.count < 2 { return vec![]; }
    let mut per_step = vec![0u32; cx.steps.count];
    let mut dur = 0u64;
    let mut names: BTreeMap<String, u64> = BTreeMap::new();
    for e in &cx.s.gpu {
        let n = match &e.kind { GpuEventKind::Sync { kind } => format!("Sync {kind}"), GpuEventKind::Api { name } if is_sync_api(name) => name.clone(), _ => continue };
        if let Some(i) = step_index(&cx.steps, e.start_ns) {
            per_step[i] += 1;
            dur += e.dur_ns();
            *names.entry(n).or_default() += 1;
        }
    }
    let hit = per_step.iter().filter(|&&c| c > 0).count();
    if hit * 2 < cx.steps.count || names.is_empty() { return vec![]; }
    let sev = dur as f64 / cx.w();
    let top = names.iter().max_by_key(|x| x.1).map(|x| x.0.clone()).unwrap_or_default();
    vec![finding("host-sync-in-loop", sev.max(0.005), format!("{top} in {hit}/{} steps", cx.steps.count), format!("{} host syncs inside steps, {:.1} us blocked ({:.1}% of step time): {:?}", per_step.iter().sum::<u32>(), dur as f64 / 1e3, sev * 100.0, names))]
}

fn r_small_kernels(cx: &Ctx, _: &[IdleGap]) -> Vec<Finding> {
    let mut ks: Vec<(u64, u64)> = cx.s.gpu.iter().filter(|e| matches!(e.kind, GpuEventKind::Kernel { .. })).map(|e| (e.start_ns, e.end_ns)).collect();
    if ks.len() < 20 { return vec![]; }
    ks.sort_unstable();
    let small = ks.iter().filter(|k| k.1 - k.0 < 10_000).count();
    let frac = small as f64 / ks.len() as f64;
    let busy: u64 = cx.busy.iter().map(|b| in_steps(&cx.steps, b.0, b.1)).sum();
    let idle = 1.0 - busy as f64 / cx.w();
    // gaps between consecutive kernels shorter than 100 us = launch overhead
    let launch_gap: u64 = ks.windows(2).map(|w| w[1].0.saturating_sub(w[0].1)).filter(|&g| g < 100_000).sum();
    let sev = (launch_gap as f64 / cx.w()).min(idle.max(0.0)) * frac;
    if frac < 0.5 || sev < 0.02 { return vec![]; }
    vec![finding("small-kernel-launch-bound", sev, format!("{small}/{} kernels < 10 us", ks.len()), format!("median launch gaps sum {:.1} us; GPU idle {:.1}% — launch overhead dominates", launch_gap as f64 / 1e3, idle * 100.0))]
}

fn memcpys<'b>(cx: &'b Ctx) -> impl Iterator<Item = (&'b GpuEvent, &'b str, u64)> {
    cx.s.gpu.iter().filter_map(|e| match &e.kind { GpuEventKind::Memcpy { kind, bytes } => Some((e, kind.as_str(), *bytes)), _ => None })
}

fn r_pageable(cx: &Ctx, _: &[IdleGap]) -> Vec<Finding> {
    let (mut n, mut d, mut b) = (0, 0u64, 0u64);
    for (e, k, by) in memcpys(cx) { if k.to_ascii_lowercase().contains("pageable") { n += 1; d += e.dur_ns(); b += by; } }
    if n == 0 { return vec![]; }
    vec![finding("memcpy-pageable", (d as f64 / cx.w()).max(0.001), format!("{n} memcpys from/to pageable host memory"), format!("{b} bytes, {:.1} us; pageable copies are staged and synchronous", d as f64 / 1e3))]
}

fn r_h2d(cx: &Ctx, _: &[IdleGap]) -> Vec<Finding> {
    if cx.steps.count < 2 { return vec![]; }
    let mut per = vec![0u32; cx.steps.count];
    let (mut d, mut b) = (0u64, 0u64);
    for (e, k, by) in memcpys(cx) {
        if !is_h2d(k) { continue; }
        if let Some(i) = step_index(&cx.steps, e.start_ns) { per[i] += 1; d += e.dur_ns(); b += by; }
    }
    let hit = per.iter().filter(|&&c| c > 0).count();
    if hit * 2 < cx.steps.count { return vec![]; }
    vec![finding("h2d-in-step", (d as f64 / cx.w()).max(0.001), format!("HtoD copies in {hit}/{} steps", cx.steps.count), format!("{} copies, {} bytes ({:.0} B/step), {:.1} us total", per.iter().sum::<u32>(), b, b as f64 / cx.steps.count as f64, d as f64 / 1e3))]
}

const OCC: &[&str] = &["sm__warps_active.avg.pct_of_peak_sustained_active", "achieved_occupancy"];
const BANK_C: &[&str] = &["l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum", "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum"];
const BANK_W: &[&str] = &["l1tex__data_pipe_lsu_wavefronts_mem_shared.sum", "l1tex__data_pipe_lsu_wavefronts_mem_shared_op_ld.sum"];
const SECT: &[&str] = &["l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"];
const REQ: &[&str] = &["l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum"];
const MEM_PCT: &[&str] = &["dram__throughput.avg.pct_of_peak_sustained_elapsed", "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed"];
const SM_PCT: &[&str] = &["sm__throughput.avg.pct_of_peak_sustained_elapsed", "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active"];

fn per_kernel(cx: &Ctx, f: impl Fn(&KernelStat, f64) -> Option<Finding> + Sync) -> Vec<Finding> {
    cx.kernels.iter().filter_map(|k| f(k, cx.share(k))).collect()
}

fn r_low_occ(cx: &Ctx, _: &[IdleGap]) -> Vec<Finding> {
    per_kernel(cx, |k, sh| {
        let mut o = metric(k, OCC)?;
        if o <= 1.0 { o *= 100.0; }
        (o < 40.0 && sh >= 0.02).then(|| finding("low-occupancy", sh * (1.0 - o / 100.0), k.name.clone(), format!("achieved occupancy {o:.1}%, kernel {:.1}% of step time", sh * 100.0)))
    })
}
fn r_spill(cx: &Ctx, _: &[IdleGap]) -> Vec<Finding> {
    per_kernel(cx, |k, sh| {
        let si = k.static_info.as_ref()?;
        let sp = si.spill_load_b + si.spill_store_b;
        (sp > 0).then(|| finding("register-spill", sh.max(0.001), k.name.clone(), format!("regs {}, spill loads {} B, stores {} B", si.regs, si.spill_load_b, si.spill_store_b)))
    })
}
fn r_bank(cx: &Ctx, _: &[IdleGap]) -> Vec<Finding> {
    per_kernel(cx, |k, sh| {
        let r = metric(k, &["shared_bank_conflict_ratio"]).or_else(|| Some(metric(k, BANK_C)? / metric(k, BANK_W)?.max(1.0)))?;
        (r > 0.1).then(|| finding("bank-conflict", sh * r / (1.0 + r), k.name.clone(), format!("shared-memory bank conflicts {:.0}% of wavefronts", r * 100.0)))
    })
}
fn r_uncoal(cx: &Ctx, _: &[IdleGap]) -> Vec<Finding> {
    per_kernel(cx, |k, sh| {
        let r = metric(k, &["sectors_per_request"]).or_else(|| Some(metric(k, SECT)? / metric(k, REQ)?.max(1.0)))?;
        (r > 4.0).then(|| finding("uncoalesced", sh * (1.0 - 4.0 / r), k.name.clone(), format!("{r:.1} sectors/request on global loads (ideal ≤ 4)")))
    })
}
fn r_bound(cx: &Ctx, _: &[IdleGap]) -> Vec<Finding> {
    per_kernel(cx, |k, sh| {
        if sh < 0.02 { return None; }
        let (mem, comp, src) = match (&k.sol, metric(k, MEM_PCT), metric(k, SM_PCT)) {
            (_, Some(m), Some(c)) => (m, c, "counters"),
            (Some(s), _, _) => (s.achieved_bw_pct, s.achieved_flops_pct, "contract SOL"),
            _ => return None,
        };
        let (id, sev) = if mem >= 60.0 && mem >= comp { ("dram-bound", sh) } else if comp >= 60.0 { ("compute-bound", sh) } else if mem < 40.0 && comp < 40.0 { ("latency-bound", sh * (1.0 - mem.max(comp) / 100.0)) } else { return None };
        Some(finding(id, sev, k.name.clone(), format!("{src}: memory {mem:.0}% / compute {comp:.0}% of peak, kernel {:.1}% of step time", sh * 100.0)))
    })
}
fn r_tail(cx: &Ctx, _: &[IdleGap]) -> Vec<Finding> {
    let mut launch: HashMap<&str, ([u32; 3], [u32; 3], u32)> = HashMap::new();
    for e in &cx.s.gpu {
        if let GpuEventKind::Kernel { name, grid, block, regs, .. } = &e.kind { launch.entry(name.as_str()).or_insert((*grid, *block, *regs)); }
    }
    per_kernel(cx, |k, sh| {
        let waves = metric(k, &["launch__waves_per_multiprocessor"]).or_else(|| {
            let (g, b, regs) = launch.get(k.name.as_str())?;
            let blocks = g.iter().map(|&x| x.max(1) as f64).product::<f64>();
            let thr = b.iter().map(|&x| x.max(1)).product::<u32>();
            let warps = thr.div_ceil(32).max(1);
            let mut bps = (64 / warps).clamp(1, 32);
            let regs = if *regs > 0 { *regs } else { k.static_info.as_ref().map(|s| s.regs).unwrap_or(0) };
            if regs > 0 { bps = bps.min((65536 / (regs * warps * 32).max(1)).max(1)); }
            Some(blocks / (cx.cfg.sm_count as f64 * bps as f64))
        })?;
        if waves <= 0.0 || waves >= 4.0 || sh < 0.01 { return None; }
        let full = waves.ceil();
        let waste = (full - waves) / full;
        (waste >= 0.15).then(|| finding("tail-effect", sh * waste, k.name.clone(), format!("{waves:.2} waves -> last wave {:.0}% full, {:.0}% of SM-time idle", (1.0 - (full - waves)) * 100.0, waste * 100.0)))
    })
}
fn r_throttle(cx: &Ctx, _: &[IdleGap]) -> Vec<Finding> {
    let d = &cx.s.device;
    if d.is_empty() { return vec![]; }
    let bad: Vec<&DeviceSample> = d.iter().filter(|x| x.throttle.iter().any(|r| throttle_re().is_match(r))).collect();
    let f = bad.len() as f64 / d.len() as f64;
    if f < 0.1 { return vec![]; }
    let maxc = d.iter().map(|x| x.sm_clock_mhz).max().unwrap_or(0).max(1) as f64;
    let mut c: Vec<u32> = bad.iter().map(|x| x.sm_clock_mhz).collect();
    c.sort_unstable();
    let drop = 1.0 - c[c.len() / 2] as f64 / maxc;
    let mut reasons: BTreeMap<&str, usize> = BTreeMap::new();
    for x in &bad { for r in &x.throttle { *reasons.entry(r.as_str()).or_default() += 1; } }
    vec![finding("throttle", f * drop.max(0.05), format!("{:.0}% of device samples throttled", f * 100.0), format!("median SM clock {} MHz vs max {maxc:.0} MHz; reasons {reasons:?}", c[c.len() / 2]))]
}

fn frac_of(cx: &Ctx, thread: Option<u64>, pred: &dyn Fn(&CpuSample) -> bool) -> (f64, usize, BTreeMap<String, usize>) {
    let mut n = 0; let mut hit = 0; let mut tops: BTreeMap<String, usize> = BTreeMap::new();
    for c in &cx.s.cpu {
        if thread.is_some_and(|t| t != c.thread) { continue; }
        n += 1;
        if pred(c) { hit += 1; *tops.entry(top_str(c)).or_default() += 1; }
    }
    (if n > 0 { hit as f64 / n as f64 } else { 0.0 }, hit, tops)
}
/// `thread = None`: whole process. `Some(_)`: evaluate every thread with >= 20 samples and
/// return the worst one (severity = fraction of that thread's time).
fn cpu_frac(cx: &Ctx, thread: Option<u64>, pred: impl Fn(&CpuSample) -> bool + Sync) -> (f64, usize, BTreeMap<String, usize>, u64) {
    if thread.is_none() { let (f, n, t) = frac_of(cx, None, &pred); return (f, n, t, 0); }
    let mut cnt: HashMap<u64, usize> = HashMap::new();
    for c in &cx.s.cpu { *cnt.entry(c.thread).or_default() += 1; }
    // only threads that actually run (parked pool / driver threads are not contention or stalls)
    cnt.into_iter().filter(|x| x.1 >= 20 && cx.active.contains(&x.0)).map(|(t, _)| { let (f, n, tops) = frac_of(cx, Some(t), &pred); (f, n, tops, t) })
        .max_by(|a, b| a.0.partial_cmp(&b.0).unwrap_or(std::cmp::Ordering::Equal).then(b.3.cmp(&a.3))).unwrap_or((0.0, 0, BTreeMap::new(), 0))
}
fn top_of(m: &BTreeMap<String, usize>) -> String {
    let mut v: Vec<_> = m.iter().collect();
    v.sort_by_key(|x| std::cmp::Reverse(*x.1));
    v.iter().take(3).map(|(k, n)| format!("{k} ×{n}")).collect::<Vec<_>>().join("; ")
}

fn r_oversub(cx: &Ctx, _: &[IdleGap]) -> Vec<Finding> {
    let (f, n, tops, _) = cpu_frac(cx, None, |c| c.state == CpuState::Ready);
    if f < 0.1 { return vec![]; }
    let threads: std::collections::HashSet<u64> = cx.s.cpu.iter().map(|c| c.thread).collect();
    let cores = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(1);
    vec![finding("cpu-oversubscription", f, format!("{} threads sampled, {cores} cores", threads.len()), format!("{n} samples runnable-but-not-running ({:.0}%); {}", f * 100.0, top_of(&tops)))]
}
fn r_lock(cx: &Ctx, _: &[IdleGap]) -> Vec<Finding> {
    let (f, n, tops, mt) = cpu_frac(cx, Some(0), |c| match &c.state {
        CpuState::Waiting { reason } => lock_re().is_match(reason) || c.stack.iter().rev().take(4).any(|fr| lock_re().is_match(&fr.func)),
        _ => false,
    });
    if f < 0.05 { return vec![]; }
    vec![finding("lock-contention", f, format!("thread {mt}"), format!("{n} samples waiting on a lock ({:.0}%): {}", f * 100.0, top_of(&tops)))]
}
fn r_python(cx: &Ctx, _: &[IdleGap]) -> Vec<Finding> {
    let (f, n, tops, mt) = cpu_frac(cx, Some(0), |c| c.state == CpuState::Running && c.stack.last().is_some_and(|l| l.lang == Lang::Python || pyinterp_re().is_match(&l.module) || pyinterp_re().is_match(&l.func)));
    if f < 0.2 { return vec![]; }
    vec![finding("python-overhead", f, format!("thread {mt}"), format!("{n} samples ({:.0}%) executing in the Python interpreter: {}", f * 100.0, top_of(&tops)))]
}
fn r_loader(cx: &Ctx, _: &[IdleGap]) -> Vec<Finding> {
    let (f, n, tops, mt) = cpu_frac(cx, Some(0), |c| {
        c.state != CpuState::Running
            && c.stack.iter().any(|fr| {
                let file = fr.file.as_deref().unwrap_or("");
                loader_re().is_match(&fr.func) || loader_re().is_match(file) || (file.contains("queue") && fr.func == "get") || (file.contains("multiprocessing") && (fr.func.contains("recv") || fr.func.contains("poll")))
            })
    });
    if f < 0.05 { return vec![]; }
    vec![finding("data-loader-stall", f, format!("thread {mt}"), format!("{n} samples ({:.0}%) waiting for the next batch: {}", f * 100.0, top_of(&tops)))]
}

pub const RULES: &[(&str, Rule)] = &[
    ("gpu-idle", r_gpu_idle), ("host-sync-in-loop", r_host_sync), ("small-kernel-launch-bound", r_small_kernels), ("memcpy-pageable", r_pageable),
    ("h2d-in-step", r_h2d), ("low-occupancy", r_low_occ), ("register-spill", r_spill), ("bank-conflict", r_bank), ("uncoalesced", r_uncoal),
    ("bound", r_bound), ("tail-effect", r_tail), ("throttle", r_throttle), ("cpu-oversubscription", r_oversub), ("lock-contention", r_lock),
    ("python-overhead", r_python), ("data-loader-stall", r_loader),
    ("comm-exposed", crate::rules2::r_comm), ("cuda-graph", crate::rules2::r_graph), ("graph-reinstantiate", crate::rules2::r_reinst),
    ("gpu-oom", crate::rules2::r_oom), ("alloc-in-step", crate::rules2::r_alloc),
];

pub fn analyze(s: &Session, cfg: &Cfg) -> Analysis {
    let cx = Ctx::new(s, cfg);
    let gaps = idle_gaps(&cx);
    let mut findings: Vec<Finding> = RULES.par_iter().flat_map_iter(|(_, r)| r(&cx, &gaps)).collect();
    findings.sort_by(|a, b| b.severity.partial_cmp(&a.severity).unwrap_or(std::cmp::Ordering::Equal).then(a.id.cmp(&b.id)));
    let busy = cx.busy.iter().map(|b| in_steps(&cx.steps, b.0, b.1)).sum();
    let mut g = gaps;
    g.truncate(50);
    let breakdown = breakdown(&cx);
    let n_cpu = s.cpu.len();
    for f in findings.iter_mut() { annotate(f, n_cpu); }
    Analysis { steps: Steps { ranges: cx.steps.ranges.iter().take(1000).copied().collect(), ..cx.steps.clone() }, breakdown, gpu_busy_ns: busy, idle_gaps: g, findings, critical_path: None, roofline: vec![],
        graphs: crate::rules2::graph_summary(s, cx.steps.count), ops: crate::rules2::op_table(s, 50), regions: crate::rules2::region_table(s), zones: crate::rules2::zone_table(s, 50), memory: crate::rules2::mem_summary(s) }
}

pub(crate) fn union(mut v: Vec<(u64, u64)>) -> Vec<(u64, u64)> {
    v.sort_unstable();
    let mut out: Vec<(u64, u64)> = vec![];
    for (a, b) in v { match out.last_mut() { Some(l) if a <= l.1 => l.1 = l.1.max(b), _ => out.push((a, b)) } }
    out
}
fn len_in(cx: &Ctx, v: &[(u64, u64)]) -> u64 { v.iter().map(|x| in_steps(&cx.steps, x.0, x.1)).sum() }

/// NCCL/RCCL/collective kernels (device names as CUPTI reports them).
pub fn is_comm_kernel(name: &str) -> bool {
    static R: OnceLock<Regex> = OnceLock::new();
    re(&R, r"(?i)^(nccl|rccl)|ncclDevKernel|ncclKernel|all_?reduce|all_?gather|reduce_?scatter|all_?to_?all|sendrecv|broadcast_kernel").is_match(name)
}
pub fn is_comm(e: &GpuEvent) -> bool {
    match &e.kind { GpuEventKind::Kernel { name, .. } => is_comm_kernel(name), GpuEventKind::Memcpy { kind, .. } => kind.starts_with("PtoP"), _ => false }
}
/// Intersection of two sorted, merged interval lists.
pub fn intersect(a: &[(u64, u64)], b: &[(u64, u64)]) -> Vec<(u64, u64)> {
    let (mut i, mut j, mut out) = (0, 0, vec![]);
    while i < a.len() && j < b.len() {
        let (lo, hi) = (a[i].0.max(b[j].0), a[i].1.min(b[j].1));
        if hi > lo { out.push((lo, hi)); }
        if a[i].1 < b[j].1 { i += 1 } else { j += 1 }
    }
    out
}

pub fn breakdown(cx: &Ctx) -> Breakdown {
    let w = cx.w();
    let k = union(cx.s.gpu.iter().filter(|e| matches!(&e.kind, GpuEventKind::Kernel { name, .. } if !is_comm_kernel(name))).map(|e| (e.start_ns, e.end_ns)).collect());
    let comm = union(cx.s.gpu.iter().filter(|e| is_comm(e)).map(|e| (e.start_ns, e.end_ns)).collect());
    let comm_t = len_in(cx, &comm);
    let comm_hidden = len_in(cx, &intersect(&comm, &k));
    let c = union(cx.s.gpu.iter().filter(|e| matches!(e.kind, GpuEventKind::Memcpy { .. } | GpuEventKind::Memset { .. }) && !is_comm(e)).map(|e| (e.start_ns, e.end_ns)).collect());
    let all = len_in(cx, &cx.busy);
    let (kt, ct) = (len_in(cx, &k), len_in(cx, &c));
    let sync = union(cx.s.gpu.iter().filter(|e| matches!(&e.kind, GpuEventKind::Sync { .. }) || matches!(&e.kind, GpuEventKind::Api { name } if is_sync_api(name))).map(|e| (e.start_ns, e.end_ns)).collect());
    let pct = |x: u64| (1000.0 * x as f64 / w).round() / 10.0;
    let overlap = (kt + ct + comm_t).saturating_sub(all).saturating_sub(comm_hidden);
    Breakdown { comm_pct: pct(comm_t), comm_overlapped_pct: pct(comm_hidden), comm_exposed_pct: pct(comm_t - comm_hidden), compute_pct: pct(kt), copy_only_pct: pct(ct - overlap.min(ct)), copy_overlapped_pct: pct(overlap), gpu_idle_pct: if cx.busy.is_empty() { 0.0 } else { pct((w as u64).saturating_sub(all)) }, host_sync_pct: pct(len_in(cx, &sync)) }
}

/// (recoverable fraction of the finding's severity, base confidence, action)
pub fn rule_meta(id: &str) -> (f64, f64, &'static str) {
    match id {
        "gpu-idle" => (0.8, 0.9, "keep the GPU fed: remove the host work/sync shown in idle gaps from the step, capture the step in a CUDA Graph, overlap host work with GPU work"),
        "host-sync-in-loop" => (1.0, 0.95, "remove per-step synchronizing calls (.item(), cudaMemcpy D2H, StreamSynchronize); keep metrics on device and read them every N steps"),
        "small-kernel-launch-bound" => (0.7, 0.85, "fuse the tiny kernels or capture the step as a CUDA Graph to remove per-launch overhead"),
        "memcpy-pageable" => (0.5, 0.95, "allocate host buffers pinned (cudaHostAlloc / pin_memory=True) and use async copies"),
        "h2d-in-step" => (0.8, 0.9, "keep the data on the GPU (GPU-resident rollout/dataset) or prefetch it on a side stream with pinned buffers"),
        "low-occupancy" => (0.3, 0.6, "raise occupancy: fewer registers/smem per block, larger grid, or a persistent occupancy-sized grid"),
        "register-spill" => (0.2, 0.8, "reduce register pressure (launch bounds, smaller tiles, recompute) to remove local-memory spills"),
        "bank-conflict" => (0.5, 0.85, "swizzle or pad the shared-memory layout"),
        "uncoalesced" => (0.5, 0.85, "map consecutive threads to consecutive addresses (SoA layout) and use 128-bit vector loads"),
        "dram-bound" => (0.3, 0.8, "move fewer bytes: fuse with neighbours, use smaller dtypes, keep data on chip"),
        "compute-bound" => (0.3, 0.8, "use tensor cores / lower precision, better tiling"),
        "latency-bound" => (0.4, 0.6, "expose more parallelism or ILP: bigger batches per launch, persistent kernels, fewer dependent loads"),
        "tail-effect" => (0.8, 0.6, "pick a grid that fills whole waves (tile size / split-k / persistent grid)"),
        "throttle" => (0.5, 0.7, "check power/thermal limits and cooling; the measured times are at reduced clocks"),
        "cpu-oversubscription" => (0.5, 0.7, "use fewer threads/workers than cores and pin them (affinity/NUMA)"),
        "lock-contention" => (0.7, 0.75, "shorten or remove the contended lock (GIL: move work to native code / processes)"),
        "python-overhead" => (0.6, 0.75, "move the hot Python loop to compiled/vectorized code (torch.compile, native kernel, vectorized env)"),
        "comm-exposed" => (0.7, 0.85, "overlap communication with compute: bucket gradients and launch all-reduce as soon as a bucket is ready (DDP buckets, async collectives on a side stream)"),
        "cuda-graph-candidate" => (0.8, 0.8, "capture the steady-state step (or the launch-heavy part) in a CUDA Graph (torch.cuda.graphs / cudaStreamBeginCapture) and replay it with one cudaGraphLaunch"),
        "graph-reinstantiate" => (0.9, 0.9, "capture and instantiate the graph once; per step only update parameters (cudaGraphExecUpdate / static input buffers) and launch"),
        "gpu-oom" => (0.0, 0.95, "reduce peak memory: free or reuse the largest live segments listed, smaller batch / activation checkpointing, or set the allocator to expandable segments"),
        "alloc-in-step" => (0.8, 0.85, "allocate device buffers once outside the step loop (or use a caching / stream-ordered pool allocator)"),
        "data-loader-stall" => (0.9, 0.75, "prefetch batches asynchronously or keep the dataset on the GPU"),
        _ => (0.3, 0.5, "see evidence"),
    }
}

/// Fill `confidence`, `expected_gain` (upper bound, fraction of step time) and `action` of a finding.
pub fn annotate(f: &mut Finding, cpu_samples: usize) {
    let (rec, mut conf, action) = rule_meta(&f.id);
    let sampled = matches!(f.id.as_str(), "cpu-oversubscription" | "lock-contention" | "python-overhead" | "data-loader-stall");
    if sampled && cpu_samples < 200 { conf *= 0.6; }
    let gain = (f.severity * rec).clamp(0.0, 0.95);
    f.confidence = (conf * 100.0).round() / 100.0;
    f.expected_gain = (gain * 1e4).round() / 1e4;
    if f.action.is_empty() { f.action = action.into(); }
}
