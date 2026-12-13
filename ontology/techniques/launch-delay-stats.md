# Pair CPU launch APIs and GPU kernels by correlation id for launch latency and short-kernel statistics (`launch-delay-stats`)

- Category: `diagnose`
- Bottleneck: `launch-overhead`
- Repositories: 1

Also known as: Pair CPU launch APIs with GPU kernels by correlation id for launch-delay and short-kernel stats

## Cases

### [facebookresearch/HolisticTraceAnalysis](../../analyses/facebookresearch__HolisticTraceAnalysis.md)

- Evidence: [hta/analyzers/cuda_kernel_analysis.py · CudaKernelAnalysis.cuda_kernel_launch_stats](https://github.com/facebookresearch/HolisticTraceAnalysis/blob/6bdc67c9cabf4ed73b380d50d7c1b04d5991b71a/hta/analyzers/cuda_kernel_analysis.py)
- Use in training: If small MLP policy/env step kernels take a few us, confirm launch-boundness with these stats
- Pitfalls: Many kernels (below runtime_cutoff) whose CPU launch time exceeds GPU execution time means launch-bound

```
# join with GPU events via correlation of cudaLaunchKernel/ExC/MemcpyAsync/MemsetAsync
runtime_cutoff: int = 50, launch_delay_cutoff: int = 100
```

