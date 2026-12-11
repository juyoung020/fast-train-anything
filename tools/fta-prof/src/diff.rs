//! Diff two sessions: per kernel, per NVTX range, step time, findings added/removed.
use crate::output::Bundle;
use crate::stats;
use fta_prof_model::*;
use serde_json::{json, Value};
use std::collections::{BTreeMap, BTreeSet};

fn agg(s: &Session) -> (BTreeMap<String, (u64, u64)>, BTreeMap<String, (u64, u64)>) {
    let (mut k, mut r): (BTreeMap<String, (u64, u64)>, BTreeMap<String, (u64, u64)>) = Default::default();
    for e in &s.gpu {
        let m = match &e.kind { GpuEventKind::Kernel { name, .. } => k.entry(name.clone()), GpuEventKind::Nvtx { name } => r.entry(name.clone()), _ => continue };
        let x = m.or_default();
        x.0 += 1;
        x.1 += e.dur_ns();
    }
    (k, r)
}

fn rows(a: &BTreeMap<String, (u64, u64)>, b: &BTreeMap<String, (u64, u64)>, sa: f64, sb: f64) -> Vec<Value> {
    // per-step normalisation (sa/sb = step counts) so runs of different length compare
    let names: BTreeSet<&String> = a.keys().chain(b.keys()).collect();
    let mut v: Vec<(f64, Value)> = names.into_iter().map(|n| {
        let (ca, ta) = a.get(n).copied().unwrap_or_default();
        let (cb, tb) = b.get(n).copied().unwrap_or_default();
        let (pa, pb) = (ta as f64 / sa / 1e3, tb as f64 / sb / 1e3);
        let status = if ca == 0 { "added" } else if cb == 0 { "removed" } else { "changed" };
        (pb - pa, json!({"name": crate::output::clip(n, 120), "name_full": n, "status": status, "calls_a": ca, "calls_b": cb, "us_per_step_a": pa, "us_per_step_b": pb,
            "delta_us_per_step": pb - pa, "delta_pct": if pa > 0.0 { 100.0 * (pb - pa) / pa } else { 0.0 },
            "avg_us_a": if ca > 0 { ta as f64 / ca as f64 / 1e3 } else { 0.0 }, "avg_us_b": if cb > 0 { tb as f64 / cb as f64 / 1e3 } else { 0.0 }}))
    }).collect();
    v.sort_by(|x, y| y.0.abs().partial_cmp(&x.0.abs()).unwrap_or(std::cmp::Ordering::Equal));
    v.into_iter().map(|x| x.1).collect()
}

fn step_durs(b: &Bundle) -> Vec<f64> { b.analysis.steps.ranges.iter().map(|r| (r.1 - r.0) as f64).collect() }

/// Per-call durations of one kernel (evenly subsampled to <= 5000).
fn kernel_durs(s: &Session, name: &str) -> Vec<f64> {
    let v: Vec<f64> = s.gpu.iter().filter_map(|e| match &e.kind { GpuEventKind::Kernel { name: n, .. } if n == name => Some(e.dur_ns() as f64), _ => None }).collect();
    if v.len() <= 5000 { return v; }
    let st = v.len() as f64 / 5000.0;
    (0..5000).map(|i| v[(i as f64 * st) as usize]).collect()
}

/// Significance of b vs a for two samples of durations (lower is better).
pub fn compare(a: &[f64], b: &[f64]) -> Value {
    let (u, z, p) = stats::mann_whitney(a, b);
    let ci = stats::bootstrap_ratio_ci(a, b, 1000);
    json!({"n_a": a.len(), "n_b": b.len(), "median_a_us": stats::median(a) / 1e3, "median_b_us": stats::median(b) / 1e3,
        "ratio": ci.map(|c| c.0), "ratio_ci95": ci.map(|c| [c.1, c.2]), "mann_whitney_u": u, "z": z, "p_value": p,
        "verdict": stats::verdict(p, ci, ALPHA, MIN_EFFECT)})
}
pub const ALPHA: f64 = 0.01;
pub const MIN_EFFECT: f64 = 0.01;

pub fn diff(a: &Bundle, b: &Bundle, limit: usize) -> Value {
    let (ka, ra) = agg(&a.session);
    let (kb, rb) = agg(&b.session);
    let sa = a.analysis.steps.count.max(1) as f64;
    let sb = b.analysis.steps.count.max(1) as f64;
    let ma = a.analysis.steps.median_ns as f64 / 1e3;
    let mb = b.analysis.steps.median_ns as f64 / 1e3;
    // findings compared by rule id (+ kernel name for per-kernel rules); `where` text of trace-wide rules contains counts
    let key = |f: &Finding| -> (String, f64) { (if f.where_.starts_with("thread ") || f.where_.contains(" in ") || f.where_.contains(" gaps ") || f.where_.contains('%') || f.where_.contains("memcpys") { f.id.clone() } else { format!("{} @ {}", f.id, crate::output::clip(&f.where_, 80)) }, f.severity) };
    let ma_f: BTreeMap<String, f64> = a.session.findings.iter().map(key).collect();
    let mb_f: BTreeMap<String, f64> = b.session.findings.iter().map(key).collect();
    let kernels = rows(&ka, &kb, sa, sb);
    let nk = kernels.len();
    let mut ranges = rows(&ra, &rb, sa, sb);
    for r in ranges.iter_mut() { if let Some(o) = r.as_object_mut() { o.remove("name_full"); } }
    let speedup = if mb > 0.0 { ma / mb } else { 0.0 };
    let step_stats = compare(&step_durs(a), &step_durs(b));
    // statistical verdict on step times; fall back to a 2 % threshold when there are < 2 steps per side
    let verdict = match step_stats["verdict"].as_str().unwrap_or("") {
        "insufficient-data" => if mb == 0.0 || ma == 0.0 { "info" } else if mb < ma * 0.98 { "faster" } else if mb > ma * 1.02 { "slower" } else { "same" },
        v => v,
    };
    let mut kernels: Vec<Value> = kernels.into_iter().take(limit).collect();
    for r in kernels.iter_mut() {
        if r["status"] != "changed" { continue; }
        let n = r["name_full"].as_str().unwrap_or("").to_string();
        r["stats"] = compare(&kernel_durs(&a.session, &n), &kernel_durs(&b.session, &n));
    }
    for r in kernels.iter_mut() { if let Some(o) = r.as_object_mut() { o.remove("name_full"); } }
    json!({
        "verdict": verdict,
        "step_us": {"a": ma, "b": mb, "speedup": speedup, "steps_a": a.analysis.steps.count, "steps_b": b.analysis.steps.count, "stats": step_stats,
            "method": format!("Mann-Whitney U (two-sided, alpha {ALPHA}) + 95% bootstrap CI of the median ratio b/a; faster/slower only if significant, CI excludes 1 and |change| >= {}%", MIN_EFFECT * 100.0)},
        "gpu_busy_pct": {"a": 100.0 * a.analysis.gpu_busy_ns as f64 / a.analysis.steps.window_ns.max(1) as f64, "b": 100.0 * b.analysis.gpu_busy_ns as f64 / b.analysis.steps.window_ns.max(1) as f64},
        "kernels_total": nk, "kernels": kernels,
        "ranges": ranges.into_iter().take(limit).collect::<Vec<_>>(),
        "findings_fixed": ma_f.keys().filter(|k| !mb_f.contains_key(*k)).collect::<Vec<_>>(),
        "findings_new": mb_f.keys().filter(|k| !ma_f.contains_key(*k)).collect::<Vec<_>>(),
        "findings_severity": ma_f.iter().filter_map(|(k, sa)| mb_f.get(k).map(|sb| json!({"finding": k, "a": sa, "b": sb}))).collect::<Vec<_>>(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    fn bundle(gemm_ns: u64, jitter: u64) -> Bundle {
        let mut s = Session::default();
        let mut t = 0u64;
        for i in 0..60u64 {
            let d = gemm_ns + (i * 7919) % jitter.max(1);
            s.gpu.push(GpuEvent { kind: GpuEventKind::Nvtx { name: "step".into() }, start_ns: t, end_ns: t + d + 50_000, ..Default::default() });
            s.gpu.push(GpuEvent { kind: GpuEventKind::Kernel { name: "gemm".into(), grid: [1; 3], block: [1; 3], smem_dyn: 0, regs: 0, graph_node: None }, start_ns: t, end_ns: t + d, ..Default::default() });
            s.gpu.push(GpuEvent { kind: GpuEventKind::Kernel { name: "relu".into(), grid: [1; 3], block: [1; 3], smem_dyn: 0, regs: 0, graph_node: None }, start_ns: t + d, end_ns: t + d + 50_000, ..Default::default() });
            t += d + 50_000;
        }
        crate::finalize(s, &crate::analyze::Cfg::for_gpu(""), None, Default::default())
    }
    #[test]
    fn significant_vs_noise() {
        let a = bundle(1_000_000, 100_000);
        let b = bundle(700_000, 100_000);
        let v = diff(&a, &b, 10);
        assert_eq!(v["verdict"], "faster", "{}", v["step_us"]);
        assert!(v["step_us"]["stats"]["p_value"].as_f64().unwrap() < 1e-6);
        let g = v["kernels"].as_array().unwrap().iter().find(|k| k["name"] == "gemm").unwrap();
        assert_eq!(g["stats"]["verdict"], "faster");
        let r = v["kernels"].as_array().unwrap().iter().find(|k| k["name"] == "relu").unwrap();
        assert_eq!(r["stats"]["verdict"], "indistinguishable");
        // same distribution -> indistinguishable
        let v = diff(&a, &bundle(1_000_000, 100_000), 10);
        assert_eq!(v["verdict"], "indistinguishable");
        assert!(v["kernels"][0].get("name_full").is_none());
    }
}
