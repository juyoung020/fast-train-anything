# Classify GPU idle time into host wait, inter-kernel gaps, and other (`gpu-idle-time-taxonomy`)

- Category: `diagnose`
- Bottleneck: `gpu-idle`, `host-sync`, `launch-overhead`, `python-overhead`
- Repositories: 1

Also known as: Classify GPU idle time into host wait, inter-kernel delay and other

## Cases

### [facebookresearch/HolisticTraceAnalysis](../../analyses/facebookresearch__HolisticTraceAnalysis.md)

- Evidence: [hta/analyzers/breakdown_analysis.py · BreakdownAnalysis._analyze_idle_time_for_stream](https://github.com/facebookresearch/HolisticTraceAnalysis/blob/6bdc67c9cabf4ed73b380d50d7c1b04d5991b71a/hta/analyzers/breakdown_analysis.py), [hta/analyzers/breakdown_analysis.py · BreakdownAnalysis._get_idle_time_for_kernels](https://github.com/facebookresearch/HolisticTraceAnalysis/blob/6bdc67c9cabf4ed73b380d50d7c1b04d5991b71a/hta/analyzers/breakdown_analysis.py)
- Use in training: In RL rollout loop traces, large host_wait share → CUDA Graphs / remove Python; large kernel_wait → kernel fusion first
- Pitfalls: Idle time = (last kernel end - first kernel start) - sum of merged kernel intervals. Overlaps across streams must be merged to avoid double counting
- Pitfalls: Last profiler iteration is truncated, so excluded

```
gpu_kernels_s["idle_interval"] = gpu_kernels_s["ts"] - gpu_kernels_s["prev_end_ts"]
# If the launch API call is later than the previous kernel end, the CPU failed to keep the queue fed
is_host_wait = gpu_kernels_s["ts_runtime"] > gpu_kernels_s["prev_end_ts"]
# If the gap is below the threshold, it is launch overhead
is_kernel_kernel_delay = ~is_host_wait & (gpu_kernels_s["idle_interval"] < consecutive_kernel_delay)
```

