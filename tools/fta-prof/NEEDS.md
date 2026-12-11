# fta-prof — requests to collector owners

fta-prof integrates the collectors as follows (see `src/run.rs`). Items below are what it still needs.

## fta-gpu-trace
- Used: injection env `CUDA_INJECTION64_PATH`, `FTA_TRACE_OUT`, `FTA_TRACE_CTL`, `FTA_TRACE_MODE=dormant`; `control::send(ctl, "flush"|"on N"|"off")`; `format::Tail` (live steady-state detection), `format::read_file`, `convert::into_session`.
- Need: `Session.meta.overhead_pct` filled by `convert::into_session` from `Stats.callback_ns` / wall time, so the report can print profiler overhead (fta-prof prints "n/a" otherwise).
- Need: memcpy `kind` string containing `Pageable` for pageable host memory and `HtoD`/`DtoH` (the `memcpy-pageable` / `h2d-in-step` rules match these substrings, case-insensitive).
- Nice: a `flush` acknowledgement (e.g. a STATE frame after the flush) so fta-prof can stop waiting on file growth (currently: 300 ms of no growth, max 3 s).

## fta-gpu-metrics
- fta-prof `--mode deep` runs a second, short pass with env `FTA_GPU_METRICS_KERNELS=<regex of top-K kernel names>`, `FTA_GPU_METRICS_SET=<comma list>` (minimal set, `run::DEEP_METRICS`), `FTA_GPU_METRICS_BUDGET_S=<secs>`, and expects the per-kernel results to arrive in the trace (or a file) as `KernelStat.metrics` keyed by the CUPTI metric names below:
  `sm__warps_active.avg.pct_of_peak_sustained_active`, `l1tex__data_bank_conflicts_pipe_lsu_mem_shared.sum`, `l1tex__data_pipe_lsu_wavefronts_mem_shared.sum`, `l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum`, `l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum`, `dram__throughput.avg.pct_of_peak_sustained_elapsed`, `sm__throughput.avg.pct_of_peak_sustained_elapsed`, `launch__waves_per_multiprocessor`; PC-sampling stall reasons into `KernelStat.stall`.
- Need: the injection-side entry point for this (no public `collect(cfg, &mut Session)` yet) — please document env names or expose a function fta-prof can call; fta-prof will adapt.

## fta-cpu-prof
- Used: `profile(&Cfg{target: Attach(pid), duration})`. Its `CpuReport::findings()` technique ids (`reduce-lock-scope`, `cuda-graphs`, `prefetch`, ...) are not ontology ids; fta-prof replaces them with `techniques::for_rule(id)`. Please use ids from `ontology/cards/card_map.yaml` or leave `techniques` empty.
- Need: a stop handle (e.g. `Arc<AtomicBool>`) so sampling can end at steady state without killing the target (attach mode keeps the target alive, so today the window is fixed up front).

## fta-gpu-static
- Static finding technique ids (`register-pressure`, `launch-bounds`, ...) are not ontology ids; fta-prof remaps by rule id.

## fta-prof-model
- `Finding` has no confidence / expected gain / action fields; fta-prof keeps them in `analysis.json` (`details`, same order as `session.findings`) and merges them into `summary.json`. Adding `confidence: f64, gain: f64, action: String` to the model would remove that side channel.
- `Meta` lacks SM count; fta-prof uses a per-GPU table (override needed for unknown GPUs). The NVML/DEVICE record has it (`grid[2]` in the trace) — please put it in `Meta`.

## fta-prof-model (chrome trace)
- `Session::to_chrome_trace` names CPU samples with `stack.first()`, but fta-cpu-prof stores stacks root .. leaf, so every sample is named `RtlUserThreadStart`. Should be `stack.last()` (leaf). fta-prof's analyzer uses root..leaf.
