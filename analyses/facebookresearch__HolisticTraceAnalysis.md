# facebookresearch/HolisticTraceAnalysis (HTA)

## Overview
An analyzer that reads the Chrome-trace JSON left by the PyTorch profiler (Kineto) for many ranks at once into a pandas DataFrame and answers "why is the GPU idle" with numbers. It judges from traces alone without modifying the training script.

## Speed claims
| Claim | Source |
|---|---|
| None (analysis tool) | - |

## Techniques
### 1. GPU idle-time classification (`gpu-idle-time-taxonomy`)
- Bottleneck: launch and host synchronization. Location: `hta/analyzers/breakdown_analysis.py::_analyze_idle_time_for_stream`
- After sorting per stream, take `ts - prev_end_ts` as the idle gap; if the launch API time (`ts_runtime`) is later than the previous kernel's end it is a **host wait** (the CPU cannot fill the queue), otherwise if the gap is shorter than the threshold it is a **kernel wait** (launch overhead), and the rest is other.
- Total idle = (last end - first start) - the sum of merged kernel intervals. Stream overlap is removed with `merge_kernel_intervals`.
- Training: if host wait is large in an RL step, remove CUDA Graph and `.item()`; if kernel wait is large, fuse.

### 2. Communication-computation overlap ratio (`comm-comp-overlap-ratio`)
```python
# communication +1/-1, computation +2/-2 → cumulative sum 3 = overlap
status_df["running"] = status_df["status"].cumsum()
overlap = status_df[status_df["running"].eq(3)]
```
A sweep line that turns interval events into integer codes and gets overlap with one sort + cumulative sum. The denominator is communication time.

### 3. Critical path (`trace-critical-path-attribution`)
`critical_path_analysis.py::CPGraph` (networkx DiGraph). Time weights on 5 kinds of edges (operator-kernel, nested dependency, launch delay, kernel-kernel delay, synchronization dependency). The edges on the longest path are classified to determine the BoundType (launch overhead, data loading, CPU, GPU compute, communication bound). `KERNEL_KERNEL_DELAY_THRESHOLD_US = 1500`.

### 4. Straggler (`straggler-rank-detection`)
The metric is the **start time** of the combination with the largest cross-rank deviation, taking nccl kernels longer than 1% of the iteration average → the last one per stream. Blocking collective communication ends together, so the rank that starts late is the slow rank.

### 5. Kernel-heat mining and launch statistics (`kernel-sequence-mining`, `launch-delay-stats`)
Join cudaLaunchKernel (ExC)/MemcpyAsync/MemsetAsync with GPU kernels via correlation id, and aggregate short kernels and long launch delays using `runtime_cutoff=50us` and `launch_delay_cutoff=100us`.

### 6. Trace parsing (`streaming-trace-parse`)
ijson (yajl2_c) streaming + per-rank multiprocessing, with name strings encoded as `TraceSymbolTable` integer ids.

## Verification and measurement
Real H100, MI250 and CPU-only traces pinned in tests/data. Loading speed via benchmarks/trace_load_benchmark.py.

## Anti-patterns
Utilization computed from the sum of kernel durations (double-counting overlap): always merge intervals first.

## Sources
- https://github.com/facebookresearch/HolisticTraceAnalysis/blob/6bdc67c9cabf4ed73b380d50d7c1b04d5991b71a/hta/analyzers/breakdown_analysis.py
- https://github.com/facebookresearch/HolisticTraceAnalysis/blob/6bdc67c9cabf4ed73b380d50d7c1b04d5991b71a/hta/analyzers/communication_analysis.py
- https://github.com/facebookresearch/HolisticTraceAnalysis/blob/6bdc67c9cabf4ed73b380d50d7c1b04d5991b71a/hta/analyzers/critical_path_analysis.py
- https://github.com/facebookresearch/HolisticTraceAnalysis/blob/6bdc67c9cabf4ed73b380d50d7c1b04d5991b71a/hta/analyzers/straggler.py
- https://github.com/facebookresearch/HolisticTraceAnalysis/blob/6bdc67c9cabf4ed73b380d50d7c1b04d5991b71a/hta/analyzers/cuda_kernel_analysis.py
