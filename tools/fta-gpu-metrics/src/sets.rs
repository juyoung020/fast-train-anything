//! Metric sets mirroring Nsight Compute sections, using metric names CUPTI enumerates for Blackwell
//! (verified against `list_metrics("GB203")`). Derived values (sectors/request, FLOPs, ...) are computed
//! in [`derive`] so we don't spend extra replay passes on them.

use std::collections::BTreeMap;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Section { SpeedOfLight, Occupancy, MemoryWorkload, LaunchStats, WarpStateStats, InstructionStats, ComputeWorkload }

pub const ALL_SECTIONS: [Section; 7] = [
    Section::SpeedOfLight, Section::Occupancy, Section::MemoryWorkload, Section::LaunchStats,
    Section::WarpStateStats, Section::InstructionStats, Section::ComputeWorkload,
];

pub fn section_metrics(s: Section) -> &'static [&'static str] {
    match s {
        Section::SpeedOfLight => &[
            "gpu__time_duration.sum",
            "sm__throughput.avg.pct_of_peak_sustained_elapsed",
            "gpu__compute_memory_throughput.avg.pct_of_peak_sustained_elapsed",
            "dram__throughput.avg.pct_of_peak_sustained_elapsed",
            "lts__throughput.avg.pct_of_peak_sustained_elapsed",
            "l1tex__throughput.avg.pct_of_peak_sustained_active",
            "sm__cycles_elapsed.avg.per_second",
            "sm__cycles_elapsed.max",
        ],
        Section::Occupancy => &[
            "sm__warps_active.avg.pct_of_peak_sustained_active",
            "sm__warps_active.avg.per_cycle_active",
        ],
        Section::MemoryWorkload => &[
            "dram__bytes_op_read.sum",
            "dram__bytes_op_write.sum",
            "lts__t_bytes.sum",
            "l1tex__t_bytes.sum",
            "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
            "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
            "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum",
            "l1tex__t_requests_pipe_lsu_mem_global_op_st.sum",
            "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
            "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
            "lts__t_sector_hit_rate.pct",
            "l1tex__t_sector_hit_rate.pct",
        ],
        Section::LaunchStats => &[
            "sm__ctas_launched.sum",
            "sm__warps_launched.sum",
        ],
        Section::WarpStateStats => &[
            "smsp__average_warp_latency_per_inst_issued.ratio",
            "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio",
            "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio",
            "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio",
            "smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio",
            "smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio",
            "smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio",
            "smsp__average_warps_issue_stalled_wait_per_issue_active.ratio",
            "smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio",
            "smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio",
        ],
        Section::InstructionStats => &[
            "smsp__inst_executed.sum",
            "sm__inst_executed.avg.per_cycle_active",
            "smsp__thread_inst_executed_per_inst_executed.ratio",
            "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum",
            "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum",
            "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum",
            "smsp__sass_thread_inst_executed_op_hfma_pred_on.sum",
            "smsp__sass_thread_inst_executed_op_dfma_pred_on.sum",
        ],
        Section::ComputeWorkload => &[
            "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active",
            "sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active",
            "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
            "smsp__issue_active.avg.pct_of_peak_sustained_active",
        ],
    }
}

/// Minimal set for top-K deep profiling: SOL + occupancy + memory bytes/coalescing + bank conflicts.
/// Chosen to fit in few passes (see `estimate_passes`).
pub const MINIMAL: &[&str] = &[
    // Single-counter proxies only: the SOL "max of breakdowns" metrics (sm__throughput 7 passes,
    // l1tex__throughput 6, gpu__compute_memory_throughput 5, lts__throughput 4 on GB203) are in FULL.
    "gpu__time_duration.sum",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__bytes_op_read.sum",
    "dram__bytes_op_write.sum",
    "lts__t_bytes.sum",
    "smsp__issue_active.avg.pct_of_peak_sustained_active",
    "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active",
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum",
    "smsp__inst_executed.sum",
];

/// Deep-mode set (fta-prof `run --mode deep`): everything the finding rules read, 9 replay passes on
/// GB203 (`pass_cost` example). Without `sm__throughput` (7 passes on its own) it is 5 passes, but the
/// compute-bound rule should use the same SOL number ncu shows, so it is kept.
/// Launch statistics (`launch__*`: waves, theoretical occupancy, registers) are not CUPTI profiler
/// metrics; the deep injection computes them from the launch config with the occupancy API.
pub const DEEP: &[&str] = &[
    "gpu__time_duration.sum",
    "sm__throughput.avg.pct_of_peak_sustained_elapsed",
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    // no dram__bytes_op_read/op_write: the counter-availability image of a live context on GB203
    // (RTX 5070 Ti, CUDA 13.3) rejects them, failing the whole config; dram__bytes.sum below is total DRAM.
    "sm__warps_active.avg.pct_of_peak_sustained_active",
    "smsp__issue_active.avg.pct_of_peak_sustained_active",
    "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active",
    "sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active",
    "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active",
    "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
    "l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum",
    "l1tex__data_pipe_lsu_wavefronts_mem_shared.sum",
    "l1tex__t_bytes_pipe_lsu_mem_local_op_ld.sum",
    "l1tex__t_bytes_pipe_lsu_mem_local_op_st.sum",
    "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_fadd_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_fmul_pred_on.sum",
    "smsp__sass_thread_inst_executed_op_hfma_pred_on.sum",
    // hierarchical roofline (fta-prof `roofline::ROOFLINE_METRICS`): bytes per level, no extra pass
    "dram__bytes.sum",
    "lts__t_bytes.sum",
    "l1tex__t_bytes.sum",
];

/// Full ncu-like default (all sections, deduped, order preserved).
pub fn full() -> Vec<&'static str> {
    let mut v: Vec<&'static str> = Vec::new();
    for s in ALL_SECTIONS { for m in section_metrics(s) { if !v.contains(m) { v.push(m); } } }
    v
}

/// Default PM-sampling (time-series) metrics. PM sampling only takes single-pass configs
/// (`cuptiPmSamplingSetConfig` -> NOT_SUPPORTED otherwise): `sm__throughput` / `lts__throughput` are
/// rejected on GB203, and only some single-pass combinations fit (dram + warps_active + issue_active is
/// rejected). This set was checked on an RTX 5070 Ti with `fixture --pm`; issue_active stands in for SM load.
pub const PM_DEFAULT: &[&str] = &[
    "dram__throughput.avg.pct_of_peak_sustained_elapsed",
    "smsp__issue_active.avg.pct_of_peak_sustained_active",
    "gr__cycles_active.avg",
];

fn get(m: &BTreeMap<String, f64>, k: &str) -> Option<f64> { m.get(k).copied() }
fn ratio(a: Option<f64>, b: Option<f64>) -> Option<f64> { match (a, b) { (Some(a), Some(b)) if b > 0.0 => Some(a / b), _ => None } }

/// Add derived metrics (prefixed `fta__`) to a raw metric map. Pure; unit-tested.
pub fn derive(m: &mut BTreeMap<String, f64>) {
    let mut add = Vec::new();
    if let Some(v) = ratio(get(m, "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum"), get(m, "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum")) { add.push(("fta__sectors_per_request_ld", v)); }
    if let Some(v) = ratio(get(m, "l1tex__t_sectors_pipe_lsu_mem_global_op_st.sum"), get(m, "l1tex__t_requests_pipe_lsu_mem_global_op_st.sum")) { add.push(("fta__sectors_per_request_st", v)); }
    // read/write split first; the split counters can be unavailable on a context (dropped), dram__bytes.sum stays
    match (get(m, "dram__bytes_op_read.sum"), get(m, "dram__bytes_op_write.sum"), get(m, "dram__bytes.sum")) {
        (Some(r), Some(w), _) => add.push(("fta__dram_bytes", r + w)),
        (_, _, Some(b)) => add.push(("fta__dram_bytes", b)),
        _ => {}
    }
    let bc: f64 = ["l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum", "l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum"].iter().filter_map(|k| get(m, k)).sum();
    if m.contains_key("l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum") { add.push(("fta__shared_bank_conflicts", bc)); }
    // FP32 FLOPs = 2*FFMA + FADD + FMUL ; FP16 FMA counted as 2 ; FP64 likewise.
    let fl = |k: &str| get(m, k).unwrap_or(0.0);
    if m.contains_key("smsp__sass_thread_inst_executed_op_ffma_pred_on.sum") {
        let f32 = 2.0 * fl("smsp__sass_thread_inst_executed_op_ffma_pred_on.sum") + fl("smsp__sass_thread_inst_executed_op_fadd_pred_on.sum") + fl("smsp__sass_thread_inst_executed_op_fmul_pred_on.sum");
        add.push(("fta__flops_fp32", f32));
        add.push(("fta__flops_fp16", 2.0 * fl("smsp__sass_thread_inst_executed_op_hfma_pred_on.sum")));
        add.push(("fta__flops_fp64", 2.0 * fl("smsp__sass_thread_inst_executed_op_dfma_pred_on.sum")));
    }
    for (k, v) in add { m.insert(k.to_string(), v); }
}
