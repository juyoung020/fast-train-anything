//! fta-gpu-metrics: hardware GPU metrics for fta-prof (fills `KernelStat.metrics`, `.stall`, `.sol`).
//!
//! Fast by default (seconds, no replay):
//!  * [`pcsamp`]  continuous PC sampling → per-kernel / per-PC / per-source-line stall histograms.
//!  * [`pmsamp`]  PM sampling → device-wide counter time series.
//!  * [`sol`]     analytic speed-of-light from contract bytes/FLOPs and measured time.
//!
//! Opt-in, budgeted:
//!  * [`range`]   Range Profiler with kernel/user/application replay, only for the top-K kernels
//!                ([`top_k_kernels`]) using [`sets::MINIMAL`]; [`estimate_passes`] lets the CLI budget it.
//!  * [`sass`]    SASS instruction-level metrics (binary patching).
//!
//! Deep mode (fta-prof `run --mode deep`): [`deep`] runs inside the target, loaded by the
//! `fta-gpu-metrics-inject` cdylib (`inject/`), and writes [`deep::DeepOut`] JSON.
//!
//! CUPTI is loaded at runtime (see [`ffi`]); nothing here links CUDA at build time.

pub mod deep;
pub mod pmrun;
pub mod ffi;
pub mod host;
pub mod ncu;
pub mod pcsamp;
pub mod pmsamp;
pub mod range;
pub mod sass;
pub mod sets;
pub mod sol;

pub use host::{estimate_passes, list_metrics, supported_chips, validate_metrics, MetricType};
pub use sol::{peak_for, peak_table, sol, DevicePeak};

use fta_prof_model::{KernelStat, Session};

/// Pick the K kernels with the largest total time (candidates for replay-based deep profiling).
pub fn top_k_kernels(kernels: &[KernelStat], k: usize) -> Vec<String> {
    let mut v: Vec<&KernelStat> = kernels.iter().collect();
    v.sort_by(|a, b| b.total_ns.cmp(&a.total_ns).then_with(|| a.name.cmp(&b.name)));
    v.into_iter().take(k).map(|k| k.name.clone()).collect()
}

/// Fill `KernelStat.sol` for every kernel whose contract (bytes, FLOPs per call) is known.
/// Uses mean duration per call. Falls back to measured `dram` bytes / derived FLOPs when the
/// contract is unknown but range-profiler metrics exist.
pub fn apply_sol(kernels: &mut [KernelStat], dev: &DevicePeak, contract: impl Fn(&str) -> Option<(f64, f64)>) {
    for k in kernels.iter_mut() {
        if k.calls == 0 || k.total_ns == 0 { continue; }
        let per_call = k.total_ns / k.calls;
        let bf = contract(&k.name).or_else(|| {
            let b = k.metrics.get("fta__dram_bytes").copied()?;
            Some((b, k.metrics.get("fta__flops_fp32").copied().unwrap_or(0.0)))
        });
        if let Some((b, f)) = bf { k.sol = Some(sol(b, f, per_call, dev)); }
    }
}

/// Convenience: merge everything collected into the session's kernel table.
pub fn fill_session(s: &mut Session, pc: Option<&pcsamp::PcAgg>, deep: Option<&mut range::DeepProfiler>, sass: Option<&sass::SassAgg>) {
    if s.kernels.is_empty() { s.kernels = s.kernel_totals(); }
    if let Some(p) = pc { p.fill(&mut s.kernels); }
    if let Some(d) = deep { d.finish(&mut s.kernels); }
    if let Some(a) = sass { a.fill(&mut s.kernels); }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;

    fn rr(name: &str, kv: &[(&str, f64)]) -> range::RangeResult {
        range::RangeResult { name: name.into(), values: kv.iter().map(|(k, v)| (k.to_string(), *v)).collect() }
    }

    #[test]
    fn aggregate_means_and_derives() {
        let r = vec![
            rr("k1", &[("l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum", 800.0), ("l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum", 100.0), ("dram__bytes_op_read.sum", 1000.0), ("dram__bytes_op_write.sum", 500.0)]),
            rr("k1", &[("l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum", 400.0), ("l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum", 100.0), ("dram__bytes_op_read.sum", 3000.0), ("dram__bytes_op_write.sum", 500.0)]),
            rr("k2", &[("sm__throughput.avg.pct_of_peak_sustained_elapsed", 42.0)]),
        ];
        let mut ks = vec![KernelStat { name: "k1".into(), calls: 5, total_ns: 50_000, ..Default::default() }];
        range::aggregate(&r, &mut ks);
        assert_eq!(ks.len(), 2);
        let k1 = &ks[0].metrics;
        assert_eq!(k1["dram__bytes_op_read.sum"], 2000.0);
        assert_eq!(k1["fta__dram_bytes"], 2500.0);
        assert_eq!(k1["fta__sectors_per_request_ld"], 6.0);
        assert_eq!(k1["fta__profiled_launches"], 2.0);
        assert_eq!(ks[1].metrics["sm__throughput.avg.pct_of_peak_sustained_elapsed"], 42.0);
    }

    #[test]
    fn derive_flops_and_bank_conflicts() {
        let mut m: BTreeMap<String, f64> = [
            ("smsp__sass_thread_inst_executed_op_ffma_pred_on.sum", 10.0), ("smsp__sass_thread_inst_executed_op_fadd_pred_on.sum", 3.0),
            ("smsp__sass_thread_inst_executed_op_fmul_pred_on.sum", 2.0), ("smsp__sass_thread_inst_executed_op_hfma_pred_on.sum", 4.0),
            ("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum", 7.0), ("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum", 1.0),
        ].iter().map(|(k, v)| (k.to_string(), *v)).collect();
        sets::derive(&mut m);
        assert_eq!(m["fta__flops_fp32"], 25.0);
        assert_eq!(m["fta__flops_fp16"], 8.0);
        assert_eq!(m["fta__shared_bank_conflicts"], 8.0);
        assert!(!m.contains_key("fta__sectors_per_request_ld"));
    }

    #[test]
    fn pc_agg_histograms() {
        let names: Vec<String> = ["smsp__pcsamp_warps_issue_stalled_long_scoreboard", "smsp__pcsamp_warps_issue_stalled_barrier", "smsp__pcsamp_warps_issue_stalled_selected"].iter().map(|s| s.to_string()).collect();
        let mut names = names;
        names.push("smsp__pcsamp_warps_issue_stalled_long_scoreboard_not_issued".into());
        let mut a = pcsamp::PcAgg::new(&[3, 7, 12, 4], &names);
        assert_eq!(a.reasons, vec!["long_scoreboard", "barrier", "selected"]);
        a.ingest("kA", 1, 0x10, [(4, 1000)].into_iter()); // _not_issued duplicate: ignored
        a.ingest("kA", 1, 0x10, [(3, 6), (12, 2)].into_iter());
        a.ingest("kA", 1, 0x20, [(7, 2), (99, 50)].into_iter()); // unknown reason ignored
        a.ingest("kA", 1, 0x10, [(3, 2)].into_iter());
        a.ingest("kB", 2, 0x10, [(12, 4)].into_iter());
        let mut ks = Vec::new();
        a.fill(&mut ks);
        let ka = ks.iter().find(|k| k.name == "kA").unwrap();
        assert_eq!(ka.metrics["fta__pc_samples"], 12.0);
        assert!((ka.stall["long_scoreboard"] - 8.0 / 12.0).abs() < 1e-12);
        assert!((ka.stall["barrier"] - 2.0 / 12.0).abs() < 1e-12);
        let hot = a.hot_pcs("kA", 1);
        assert_eq!((hot[0].1, hot[0].2), (0x10, 10));
        assert_eq!(a.pcs.len(), 3);
    }

    #[test]
    fn sol_classification() {
        let d = peak_for("NVIDIA GeForce RTX 5070 Ti").expect("peak");
        assert!((d.fp32_flops / 1e12 - 43.94).abs() < 0.1);
        // 896 MB in 1 ms = 896 GB/s -> 100 % BW
        let s = sol(896e6, 1e6, 1_000_000, &d);
        assert!((s.achieved_bw_pct - 100.0).abs() < 1e-9);
        assert_eq!(s.bound, "memory");
        let s = sol(1e3, 40e9, 1_000_000, &d);
        assert_eq!(s.bound, "compute");
        let s = sol(1e3, 1e3, 1_000_000, &d);
        assert_eq!(s.bound, "latency");
        assert!(d.ridge() > 40.0 && d.ridge() < 60.0);
    }

    #[test]
    fn apply_sol_and_top_k() {
        let d = peak_for("RTX 5070 Ti").unwrap();
        let mut ks = vec![
            KernelStat { name: "a".into(), calls: 2, total_ns: 2_000_000, ..Default::default() },
            KernelStat { name: "b".into(), calls: 1, total_ns: 5_000_000, ..Default::default() },
            KernelStat { name: "c".into(), calls: 1, total_ns: 100, ..Default::default() },
        ];
        assert_eq!(top_k_kernels(&ks, 2), vec!["b", "a"]);
        apply_sol(&mut ks, &d, |n| (n == "a").then_some((896e6, 0.0)));
        assert!((ks[0].sol.as_ref().unwrap().achieved_bw_pct - 100.0).abs() < 1e-9);
        assert!(ks[1].sol.is_none());
    }

    #[test]
    fn ncu_csv_details_and_raw() {
        let details = "==PROF== Connected\n\"ID\",\"Process ID\",\"Kernel Name\",\"Metric Name\",\"Metric Unit\",\"Metric Value\"\n\"0\",\"1\",\"k(float*)\",\"dram__bytes_op_read.sum\",\"byte\",\"1,048,576\"\n\"0\",\"1\",\"k(float*)\",\"sm__throughput.avg.pct_of_peak_sustained_elapsed\",\"%\",\"12.5\"\n\"1\",\"1\",\"k(float*)\",\"dram__bytes_op_read.sum\",\"byte\",\"7\"\n";
        let p = ncu::parse(details);
        assert_eq!(p.len(), 2);
        assert_eq!(p[0].1["dram__bytes_op_read.sum"], 1048576.0);
        assert_eq!(p[0].1["sm__throughput.avg.pct_of_peak_sustained_elapsed"], 12.5);
        let raw = "\"ID\",\"Kernel Name\",\"dram__bytes_op_read.sum\",\"gpu__time_duration.sum\"\n\"\",\"\",\"byte\",\"ns\"\n\"0\",\"k\",\"2,048\",\"1500\"\n";
        let p = ncu::parse(raw);
        assert_eq!(p.len(), 1);
        assert_eq!(p[0].1["gpu__time_duration.sum"], 1500.0);
        assert_eq!(ncu::split_csv("\"a,b\",\"c\"\"d\",e"), vec!["a,b", "c\"d", "e"]);
    }

    #[test]
    fn pm_series_mean_over() {
        let s = pmsamp::PmSeries { metrics: vec!["m".into()], start_ns: vec![0, 10, 20], end_ns: vec![10, 20, 30], values: vec![vec![10.0, 20.0, 30.0]], overflow: false };
        assert_eq!(s.mean_over("m", 5, 15), Some(15.0));
        assert_eq!(s.mean_over("m", 100, 200), None);
    }

    #[test]
    fn metric_sets_are_unique() {
        let f = sets::full();
        let mut d = f.clone(); d.sort(); d.dedup();
        assert_eq!(d.len(), f.len());
        for m in sets::MINIMAL { assert!(m.contains("__") && m.contains('.')); }
    }

    /// Host-only CUPTI (no GPU work): metric enumeration and validation for GB203 (RTX 5070 Ti).
    /// Skips silently when CUPTI is not installed.
    #[test]
    fn host_metric_names_valid_for_gb203() {
        if ffi::cupti().is_err() { eprintln!("CUPTI not found; skipping"); return; }
        let all = list_metrics("GB203").unwrap();
        assert!(all.len() > 1000, "{}", all.len());
        let full = sets::full();
        let (ok, bad) = validate_metrics("GB203", host::ProfilerKind::Range, &full).unwrap();
        assert!(bad.is_empty(), "invalid metric names: {bad:?}");
        assert_eq!(ok.len(), full.len());
        let p_min = estimate_passes("GB203", sets::MINIMAL).unwrap();
        let p_full = estimate_passes("GB203", &full).unwrap();
        eprintln!("passes: minimal={p_min} full={p_full}");
        assert!(p_min >= 1 && p_min <= p_full);
        let (_, bad) = validate_metrics("GB203", host::ProfilerKind::Range, sets::DEEP).unwrap();
        assert!(bad.is_empty(), "invalid deep metrics: {bad:?}");
        let p_deep = estimate_passes("GB203", sets::DEEP).unwrap();
        eprintln!("passes: deep={p_deep}");
        assert!(p_deep <= 9, "deep set grew to {p_deep} passes");
        let (pm_ok, pm_bad) = validate_metrics("GB203", host::ProfilerKind::PmSampling, sets::PM_DEFAULT).unwrap();
        eprintln!("pm ok={pm_ok:?} bad={pm_bad:?}");
        assert!(!pm_ok.is_empty());
        let sass = sass::list("GB203").unwrap();
        eprintln!("{} SASS metrics", sass.len());
    }

    #[test]
    fn dram_bytes_falls_back_to_total() {
        let mut m = std::collections::BTreeMap::from([("dram__bytes.sum".to_string(), 138e6)]);
        sets::derive(&mut m);
        assert_eq!(m["fta__dram_bytes"], 138e6);
    }

    /// Regression: one metric the context rejects made cuptiProfilerHostConfigAddMetrics fail the whole
    /// deep set (INVALID_PARAMETER, 0 replay passes). The split keeps the accepted ones.
    #[test]
    fn split_keeps_accepted_metrics() {
        if ffi::cupti().is_err() { eprintln!("CUPTI not found; skipping"); return; }
        let ms: Vec<std::ffi::CString> = ["dram__bytes.sum", "no__such_metric.sum", "gpu__time_duration.sum"].iter().map(|m| std::ffi::CString::new(*m).unwrap()).collect();
        let (ok, bad) = range::split_available("GB203", &[], &ms).unwrap();
        assert_eq!(ok.len(), 2);
        assert_eq!(bad, vec!["no__such_metric.sum".to_string()]);
    }
}
