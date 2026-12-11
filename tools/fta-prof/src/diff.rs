//! Diff two sessions: per kernel, per NVTX range, step time, findings added/removed.
use crate::output::Bundle;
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
        (pb - pa, json!({"name": crate::output::clip(n, 120), "status": status, "calls_a": ca, "calls_b": cb, "us_per_step_a": pa, "us_per_step_b": pb,
            "delta_us_per_step": pb - pa, "delta_pct": if pa > 0.0 { 100.0 * (pb - pa) / pa } else { 0.0 },
            "avg_us_a": if ca > 0 { ta as f64 / ca as f64 / 1e3 } else { 0.0 }, "avg_us_b": if cb > 0 { tb as f64 / cb as f64 / 1e3 } else { 0.0 }}))
    }).collect();
    v.sort_by(|x, y| y.0.abs().partial_cmp(&x.0.abs()).unwrap_or(std::cmp::Ordering::Equal));
    v.into_iter().map(|x| x.1).collect()
}

pub fn diff(a: &Bundle, b: &Bundle, limit: usize) -> Value {
    let (ka, ra) = agg(&a.session);
    let (kb, rb) = agg(&b.session);
    let sa = a.analysis.steps.count.max(1) as f64;
    let sb = b.analysis.steps.count.max(1) as f64;
    let ma = a.analysis.steps.median_ns as f64 / 1e3;
    let mb = b.analysis.steps.median_ns as f64 / 1e3;
    let fa: BTreeSet<(&str, &str)> = a.session.findings.iter().map(|f| (f.id.as_str(), f.where_.as_str())).collect();
    let fb: BTreeSet<(&str, &str)> = b.session.findings.iter().map(|f| (f.id.as_str(), f.where_.as_str())).collect();
    let kernels = rows(&ka, &kb, sa, sb);
    let ranges = rows(&ra, &rb, sa, sb);
    let speedup = if mb > 0.0 { ma / mb } else { 0.0 };
    json!({
        "verdict": if mb == 0.0 || ma == 0.0 { "info" } else if mb < ma * 0.98 { "faster" } else if mb > ma * 1.02 { "slower" } else { "same" },
        "step_us": {"a": ma, "b": mb, "speedup": speedup, "steps_a": a.analysis.steps.count, "steps_b": b.analysis.steps.count},
        "gpu_busy_pct": {"a": 100.0 * a.analysis.gpu_busy_ns as f64 / a.analysis.steps.window_ns.max(1) as f64, "b": 100.0 * b.analysis.gpu_busy_ns as f64 / b.analysis.steps.window_ns.max(1) as f64},
        "kernels_total": kernels.len(), "kernels": kernels.into_iter().take(limit).collect::<Vec<_>>(),
        "ranges": ranges.into_iter().take(limit).collect::<Vec<_>>(),
        "findings_fixed": fa.difference(&fb).map(|x| format!("{} @ {}", x.0, crate::output::clip(x.1, 80))).collect::<Vec<_>>(),
        "findings_new": fb.difference(&fa).map(|x| format!("{} @ {}", x.0, crate::output::clip(x.1, 80))).collect::<Vec<_>>(),
    })
}
