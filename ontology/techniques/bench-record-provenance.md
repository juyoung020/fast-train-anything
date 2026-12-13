# Record git revision and hardware as JSON (`bench-record-provenance`)

- Category: `measurement`
- Bottleneck: `correctness-risk`, `measurement-error`
- Repositories: 12

Also known as: --batches records steady-state throughput JSON with git revision and environment / Benchmark experiment scripts pin the CPU governor, turbo off and CPU affinity and record the conditions / Minimal report recording cache state, request size, queue depth and commit / One document with per-backend fit/predict times + dispatch overhead + numerical equivalence (RRSE, maximum difference) + even development-version vs PyPI v0.8.0 identity / Per-version benchmarks — rebuild release-date-resolved stacks (uv --require-hashes), chart only same host (no mixing), no average headline, time and memory probes / Record CPU model, thread count and OS in bench results; report (markdown+SVG card) uses saved bench only; Android device evidence in a separate section / Record FPS·VRAM·GPU utilization·driver·git commit per task×backend×workload to CSV / Record device, package versions and op counts per export in turnkey_stats.yaml / Record git revision, CPU and thread count in the benchmark result JSON, and compare two records / Record original checkpoint SHA-256, pre-evaluation selection rule, exact parameter count and training device-time; never infer accelerator from cluster name / Store the profile job id, tool versions (litert, qairt), NPU layer count and peak-memory range along with results / Submit system JSON (accelerators, interconnect, host CPU, memory) and logs together with results

## Cases

### [EL4CTEO/fast-anything](../../analyses/EL4CTEO__fast-anything.md)

- Evidence: [src/bench.rs · Scope::here / cpu_model](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/bench.rs), [src/report.rs · report](https://github.com/EL4CTEO/fast-anything/blob/27cb75353acedd90265336cb78297d2052f60275/src/report.rs)
- Use in training: Always attach hardware info to training speed reports
- Pitfalls: ART time and host time are not compared

### [FluidsBench/fluidsbench-submission](../../analyses/FluidsBench__fluidsbench-submission.md)

- Evidence: [METHODOLOGY.md · raw-file SHA-256 and pre-evaluation selection rule](https://github.com/FluidsBench/fluidsbench-submission/blob/b5c75604fdb9ad8bf0654dba8c28e146ef3d62af/METHODOLOGY.md)
- Use in training: Record checkpoint hashes and selection rules in training comparisons to prevent post-hoc selection bias.
- Pitfalls: never tune on test labels

### [JustVugg/colibri](../../analyses/JustVugg__colibri.md)

- Evidence: [docs/benchmarking.md · Minimum viable report](https://github.com/JustVugg/colibri/blob/3f367b9bd0b426db1856948c0df94219e1b1a0b7/docs/benchmarking.md)
- Use in training: Data loading benches must state cold/warm cache and measure with real access patterns (block size, concurrency).
- Pitfalls: 75 MB/s to 3683 MB/s on the same disk depending on method — warm page cache mistaken for device performance

### [RobotLocomotion/drake](../../analyses/RobotLocomotion__drake.md)

- Evidence: [tools/performance/benchmark_tool.py · CpuSpeedSettings.set_cpu_governor (cpupower frequency-set --governor) / NO_TURBO_CONTROL_FILE](https://github.com/RobotLocomotion/drake/blob/b7e435642eec13fdfa17b15b1c892ede74df4c6b/tools/performance/benchmark_tool.py), [multibody/benchmarking/README.md · cassie_experiment ("controlling cpu throttling and by setting a cpu affinity mask")](https://github.com/RobotLocomotion/drake/blob/b7e435642eec13fdfa17b15b1c892ede74df4c6b/multibody/benchmarking/README.md)
- Use in training: Before comparing step speeds, reduce variance with governor performance, turbo off and core pinning.
- Pitfalls: README - compare only on the same machine and same software environment, the git hash is not yet recorded

### [camUrban/PteraSoftware](../../analyses/camUrban__PteraSoftware.md)

- Evidence: [docs/website/performance.md · Methodology / Notes on what's shown](https://github.com/camUrban/PteraSoftware/blob/1c7b09f84910baf851b4d4d471c71c6f7be6f5e0/docs/website/performance.md), [docs/_static/benchmarks/host.json · host snapshot](https://github.com/camUrban/PteraSoftware/blob/1c7b09f84910baf851b4d4d471c71c6f7be6f5e0/docs/_static/benchmarks/host.json)
- Use in training: Compare speed across versions with pinned dependencies, the same host, and per-config comparisons.
- Pitfalls: The benchmark archive itself is private

```
The publishing step refuses to emit a chart that mixes bars from different hosts
No aggregate or "headline" speedup is reported.
```

### [giovannicatalani/jax-rans](../../analyses/giovannicatalani__jax-rans.md)

- Evidence: [scripts/benchmark.py · --batches JSON output](https://github.com/giovannicatalani/jax-rans/blob/f3e67e8042f6993f1f1fccf4c7dc5b788c7f97c9/scripts/benchmark.py)
- Use in training: Attach commit and machine info to every benchmark result file for regression comparison.

### [isaac-sim/IsaacLab](../../analyses/isaac-sim__IsaacLab.md)

- Evidence: [docs/source/_static/benchmarks/environment-performance.csv · header total_fps_mean,total_fps_std,total_fps_peak,vram_*,gpu_util_*,git_commit](https://github.com/isaac-sim/IsaacLab/blob/fc1f5ea4b6066913c85529761e748186f255189b/docs/source/_static/benchmarks/environment-performance.csv)
- Use in training: Record sim throughput and training throughput separately, with mean·std·max and hardware info
- Pitfalls: Report runtime (no policy) and training separately — mixing makes comparison impossible

```
benchmark_date_utc,...,num_envs,seed,measured_iterations,total_fps_mean,total_fps_std,total_fps_peak,vram_mean_gb,...,nvidia_driver_version,git_commit
```

### [mlcommons/training_results_v6.0](../../analyses/mlcommons__training_results_v6.0.md)

- Evidence: [NVIDIA/systems/theia_ngpu8_ngc26.04_nemo.json · system_name, accelerator_interconnect](https://github.com/mlcommons/training_results_v6.0/blob/eabf23a07b2a0c60a289ff871dc3a46fff0d0421/NVIDIA/systems/theia_ngpu8_ngc26.04_nemo.json)
- Use in training: Leave a hardware, driver and container-version JSON with every training-speed record

### [onnx/models](../../analyses/onnx__models.md)

- Evidence: [Computer_Vision/efficientnet_b0_Opset17_timm/turnkey_stats.yaml · system_info / onnx_ops_counter / completed_build_stages](https://github.com/onnx/models/blob/c5cae0f1942c8d7727372c7b1f6b485aa39e4421/Computer_Vision/efficientnet_b0_Opset17_timm/turnkey_stats.yaml)
- Use in training: Save device, version and op composition together with policy export and inference benchmark results to ensure reproducibility.

### [qualcomm/ai-hub-models](../../analyses/qualcomm__ai-hub-models.md)

- Evidence: [src/qai_hub_models/models/yolov11_det/perf.yaml · profile_job / tool_versions / layer_counts](https://github.com/qualcomm/ai-hub-models/blob/f590637b947711f203b6eb99a0a417cd2c73ebe8/src/qai_hub_models/models/yolov11_det/perf.yaml)
- Use in training: Leave tool versions and the number of layers placed on the accelerator in measurement records to trace regression causes
- Pitfalls: NPU layer count < total means there are CPU-fallback layers - the number one latency cause

```
layer_counts: {npu: 349, total: 349}
profile_job: {id: jgdydj8zg, status: Passed}
tool_versions: {litert: 1.4.2, qairt: 2.51.0.260929181845}
```

### [radarsimx/radarsimpy](../../analyses/radarsimx__radarsimpy.md)

- Evidence: [benchmarks/bench_sbr.py · --out baseline.json / --compare](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/benchmarks/bench_sbr.py), [benchmarks/baseline/gpu_after.json · environment.radarsimpy_rev / radarsimcpp_rev](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/benchmarks/baseline/gpu_after.json)
- Use in training: Record commit, machine and thread settings in the result JSON for training-throughput measurements too, for cross-commit comparison
- Pitfalls: OpenMP runtimes spin-wait between parallel regions, so CPU time is not useful work - judge by wall clock (bench_sbr.py docstring)

### [wilsonrljr/sysidentpy](../../analyses/wilsonrljr__sysidentpy.md)

- Evidence: [docs/en/user-guide/how-to/array-api-benchmark.md · 7. Consistency Validation / 9. Local (dev) vs PyPI](https://github.com/wilsonrljr/sysidentpy/blob/486612c9fa4f9f1c8f50f98ce375a651958320c5/docs/en/user-guide/how-to/array-api-benchmark.md), [examples/array-api-benchmark.ipynb · notebook](https://github.com/wilsonrljr/sysidentpy/blob/486612c9fa4f9f1c8f50f98ce375a651958320c5/examples/array-api-benchmark.ipynb)
- Use in training: When introducing an accelerated backend, publish a speed table together with a result-equivalence table.
- Pitfalls: No description of repetition count or warmup (looks like a single measurement - inferred)

