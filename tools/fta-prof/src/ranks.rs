//! Multi-rank aggregation. Each run writes a small `rank.json` (per-step durations split into
//! compute / communication / other — no raw trace); `fta-prof merge <dir...>` aligns steps by
//! index and finds stragglers.
//!
//! Straggler model (synchronous data parallel): collectives make every rank wait for the
//! slowest one, so step times equalise and the slow rank shows up as *more non-communication
//! time* (compute + host) and *less time inside collectives* than its peers. Without
//! communication kernels the ranks are independent and the slowest step time is used.
use crate::analyze::{intersect, is_comm, union};
use crate::output::Bundle;
use fta_prof_model::{Finding, GpuEventKind};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::path::Path;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RankStep { pub dur_ns: u64, pub comm_ns: u64, pub compute_ns: u64 }

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
#[serde(default)]
pub struct RankSummary {
    pub rank: u32,
    pub world_size: Option<u32>,
    pub host: String,
    pub gpu: String,
    pub step_source: String,
    pub steps: Vec<RankStep>,
}

fn clip_len(v: &[(u64, u64)], a: u64, b: u64) -> u64 { v.iter().map(|x| b.min(x.1).saturating_sub(a.max(x.0))).sum() }

pub fn rank_summary(b: &Bundle) -> RankSummary {
    let s = &b.session;
    let comm = union(s.gpu.iter().filter(|e| is_comm(e)).map(|e| (e.start_ns, e.end_ns)).collect());
    let comp = union(s.gpu.iter().filter(|e| matches!(e.kind, GpuEventKind::Kernel { .. }) && !is_comm(e)).map(|e| (e.start_ns, e.end_ns)).collect());
    let _ = intersect;
    let steps = b.analysis.steps.ranges.iter().take(5000).map(|&(a, z)| RankStep { dur_ns: z - a, comm_ns: clip_len(&comm, a, z), compute_ns: clip_len(&comp, a, z) }).collect();
    RankSummary { rank: s.meta.rank.unwrap_or(0), world_size: s.meta.world_size, host: s.meta.host.clone(), gpu: s.meta.gpu_name.clone(), step_source: b.analysis.steps.source.clone(), steps }
}

fn median(v: &mut [f64]) -> f64 { if v.is_empty() { return 0.0; } v.sort_by(|a, b| a.partial_cmp(b).unwrap()); v[v.len() / 2] }

/// Merge rank summaries. `warmup` leading steps are skipped.
pub fn merge(ranks: &[RankSummary], warmup: usize) -> Value {
    let n = ranks.iter().map(|r| r.steps.len()).min().unwrap_or(0);
    if ranks.len() < 2 || n <= warmup + 2 { return json!({"verdict": "insufficient-data", "ranks": ranks.len(), "aligned_steps": n}); }
    let idx = warmup..n;
    let has_comm = ranks.iter().any(|r| r.steps.iter().any(|s| s.comm_ns > 0));
    // per rank per step: the quantity that makes a rank slow
    let load = |s: &RankStep| if has_comm { s.dur_ns.saturating_sub(s.comm_ns) as f64 } else { s.dur_ns as f64 };
    let mut slowest_count = vec![0usize; ranks.len()];
    let mut excess: Vec<Vec<f64>> = vec![vec![]; ranks.len()];
    for i in idx.clone() {
        let l: Vec<f64> = ranks.iter().map(|r| load(&r.steps[i])).collect();
        let mut sorted = l.clone();
        let med = median(&mut sorted);
        let (arg, _) = l.iter().enumerate().fold((0, f64::MIN), |a, (j, &x)| if x > a.1 { (j, x) } else { a });
        slowest_count[arg] += 1;
        for (j, &x) in l.iter().enumerate() { excess[j].push(x - med); }
    }
    let steps = idx.len();
    let mut step_med: Vec<f64> = idx.clone().flat_map(|i| ranks.iter().map(move |r| r.steps[i].dur_ns as f64)).collect();
    let step_median = median(&mut step_med);
    let per_rank: Vec<Value> = ranks.iter().enumerate().map(|(j, r)| {
        let mut d: Vec<f64> = r.steps[warmup..n].iter().map(|s| s.dur_ns as f64).collect();
        let mut c: Vec<f64> = r.steps[warmup..n].iter().map(|s| s.comm_ns as f64).collect();
        let mut l: Vec<f64> = r.steps[warmup..n].iter().map(load).collect();
        let mut e = excess[j].clone();
        json!({"rank": r.rank, "host": r.host, "step_median_us": median(&mut d) / 1e3, "comm_median_us": median(&mut c) / 1e3, "load_median_us": median(&mut l) / 1e3,
            "excess_median_us": median(&mut e) / 1e3, "slowest_in_pct": 100.0 * slowest_count[j] as f64 / steps as f64})
    }).collect();
    // straggler: slowest in most steps and its median excess is a real share of the step
    let mut findings: Vec<Finding> = vec![];
    for (j, r) in ranks.iter().enumerate() {
        let mut e = excess[j].clone();
        let ex = median(&mut e);
        let frac = slowest_count[j] as f64 / steps as f64;
        if frac >= 0.5 && ex > 0.03 * step_median {
            let sev = (ex / step_median.max(1.0)).min(1.0);
            let mut others_comm: Vec<f64> = ranks.iter().enumerate().filter(|(k, _)| *k != j).flat_map(|(_, o)| o.steps[warmup..n].iter().map(|s| s.comm_ns as f64)).collect();
            let mut own_comm: Vec<f64> = r.steps[warmup..n].iter().map(|s| s.comm_ns as f64).collect();
            let wait = median(&mut others_comm) - median(&mut own_comm);
            findings.push(Finding { id: "straggler-rank".into(), severity: (sev * 1e4).round() / 1e4, where_: format!("rank {} ({})", r.rank, r.host),
                evidence: format!("slowest rank in {:.0}% of {steps} aligned steps; {} {:.1} us/step above the rank median ({:.1}% of the {:.1} us step){}", frac * 100.0,
                    if has_comm { "non-communication time" } else { "step time" }, ex / 1e3, 100.0 * sev, step_median / 1e3,
                    if has_comm { format!("; peers spend {:.1} us/step more inside collectives waiting for it", wait / 1e3) } else { String::new() }),
                techniques: crate::techniques::for_rule("straggler-rank"), confidence: if frac >= 0.8 { 0.9 } else { 0.7 }, expected_gain: (sev * 0.9 * 1e4).round() / 1e4,
                action: "balance the work of this rank (data shard size, dataloader workers, host contention, GPU clocks/throttle on its device) or check its hardware".into() });
        }
    }
    json!({"verdict": if findings.is_empty() { "clean" } else { "bottleneck" }, "ranks": ranks.len(), "aligned_steps": steps, "communication": has_comm,
        "step_median_us": step_median / 1e3, "per_rank": per_rank, "findings": findings})
}

pub fn load(dir: &Path) -> Result<RankSummary, String> {
    let b = std::fs::read(dir.join("rank.json")).map_err(|e| format!("{}: {e}", dir.join("rank.json").display()))?;
    serde_json::from_slice(&b).map_err(|e| e.to_string())
}

#[cfg(test)]
mod tests {
    use super::*;
    fn rank(r: u32, extra: u64, comm: bool) -> RankSummary {
        // synchronous DP: every rank's step = 10 ms + max extra; slow rank computes longer, others wait in comm
        let steps = (0..60).map(|i| {
            let jitter = (i * 37 % 11) as u64 * 20_000;
            let compute = 8_000_000 + extra + jitter;
            if comm { RankStep { dur_ns: 10_000_000 + 1_500_000, comm_ns: 10_000_000 + 1_500_000 - compute - 500_000, compute_ns: compute } }
            else { RankStep { dur_ns: compute + 500_000, comm_ns: 0, compute_ns: compute } }
        }).collect();
        RankSummary { rank: r, host: format!("h{r}"), steps, ..Default::default() }
    }
    #[test]
    fn finds_straggler_with_and_without_comm() {
        for comm in [true, false] {
            let rs = vec![rank(0, 0, comm), rank(1, 0, comm), rank(2, 1_500_000, comm), rank(3, 0, comm)];
            let v = merge(&rs, 5);
            let f = v["findings"].as_array().unwrap();
            assert_eq!(f.len(), 1, "{v}");
            assert_eq!(f[0]["where_"], "rank 2 (h2)");
            assert!(f[0]["evidence"].as_str().unwrap().contains("100%"), "{v}");
        }
        let even = vec![rank(0, 0, true), rank(1, 0, true), rank(2, 0, true)];
        assert_eq!(merge(&even, 5)["verdict"], "clean");
    }
}
