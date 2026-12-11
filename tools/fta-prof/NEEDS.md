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
- `Cfg::stop` (StopHandle) is used by `attach` to end CPU sampling at steady state / budget.

## fta-gpu-static
- Static finding technique ids (`register-pressure`, `launch-bounds`, ...) are not ontology ids; fta-prof remaps by rule id.

## deep mode (run.rs owner)
- The hierarchical roofline (`src/roofline.rs`) reads per-level bytes and FLOP counts when present: `roofline::ROOFLINE_METRICS` (`dram__bytes.sum`, `lts__t_bytes.sum`, `l1tex__t_bytes.sum`, `smsp__sass_thread_inst_executed_op_{ffma,fadd,fmul}_pred_on.sum`). Adding them to the deep metric set turns contract-only roofline points into measured L1/L2/DRAM points. Values are read as per-launch.

## fta-cpu-prof (symbolization)
- fta-prof now has `symbolize.rs` (ELF64 + DWARF `.debug_line`, PDB C13 line tables, disk cache, batch by sorted address). It reuses `fta_cpu_prof::pe` / `pdb::load_functions` for names. The Linux sampler's private ELF reader (`linux.rs`) and the Windows sampler could call it to get file:line for native frames; that needs the sampler to keep (module path, RVA) per frame.
