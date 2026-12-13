# Build a CPU op/launch/kernel dependency graph from traces and classify the bottleneck via the critical path (`trace-critical-path-attribution`)

- Category: `diagnose`
- Bottleneck: `communication`, `dataloader-stall`, `host-sync`, `launch-overhead`
- Repositories: 1

Also known as: Build a CPU op / launch / kernel dependency graph from traces and classify the bottleneck by the longest path

## Cases

### [facebookresearch/HolisticTraceAnalysis](../../analyses/facebookresearch__HolisticTraceAnalysis.md)

- Evidence: [hta/analyzers/critical_path_analysis.py · CPGraph, CPEdgeType, BoundType](https://github.com/facebookresearch/HolisticTraceAnalysis/blob/6bdc67c9cabf4ed73b380d50d7c1b04d5991b71a/hta/analyzers/critical_path_analysis.py)
- Use in training: Optimize kernels 'on the path' first, not the longest-running kernel, to cut step time
- Pitfalls: Path is wrong unless syncs like cudaEventSynchronize/cudaStreamWaitEvent are added as SYNC_DEPENDENCY edges
- Pitfalls: Zero-weight launch edges must be added to keep causality for later what-if sims (optional)

```
OPERATOR_KERNEL / DEPENDENCY / KERNEL_LAUNCH_DELAY / KERNEL_KERNEL_DELAY / SYNC_DEPENDENCY
BoundType: GPU_KERNEL_KERNEL_OVERHEAD, GPU_KERNEL_LAUNCH_OVERHEAD, DATA_LOADING,
           CPU_BOUND, GPU_COMPUTE_BOUND, GPU_COMMUNICATION_BOUND
```

