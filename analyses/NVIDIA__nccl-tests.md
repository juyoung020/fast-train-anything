# NVIDIA/nccl-tests analysis

Commit 826b3e67e00e479cba37196806a5e310bf1adb20

## Overview
NCCL performance and correctness benchmark. Its key value is the definition of **bus bandwidth (busbw)**: the algorithm bandwidth `algbw = S/t` multiplied by a per-operation factor so that it can be compared directly with the link bandwidth B regardless of the rank count.

## Speed claims
None (a measurement tool).

## Techniques
### busbw metric (bus-bandwidth-metric)
The optimal time of all-reduce is `t = (S/B)·2(n-1)/n`, so `busbw = algbw·2(n-1)/n`. For reduce-scatter and all-gather, `(n-1)/n`. `src/all_reduce.cu::AllReduceGetBw`:
```c
double factor = ((double)(2*(nranks - 1)))/((double)nranks);
*busBw = baseBw * factor;
```
- Use in training: compute what percentage of the link limit gradient synchronization reaches, to judge whether communication is the bottleneck.

### Measurement loop (measure-warmup-batch-sync, group-aggregated-collectives, cuda-graph-capture)
`src/common.cu`: after warm-up (default 1), iters (default 20) x agg_iters are grouped and timed at once, with the average across ranks via `Allreduce(&deltaSec, average)`. Options for CUDA Graph replay time and blocking mode.

## Verification
`CheckData` compares expected values element by element and prints the number of wrong elements.

## Anti-patterns
Comparing algbw across experiments with different rank counts (the upper limits differ).

## Sources
- https://github.com/NVIDIA/nccl-tests/blob/826b3e67e00e479cba37196806a5e310bf1adb20/doc/PERFORMANCE.md
- https://github.com/NVIDIA/nccl-tests/blob/826b3e67e00e479cba37196806a5e310bf1adb20/src/all_reduce.cu
- https://github.com/NVIDIA/nccl-tests/blob/826b3e67e00e479cba37196806a5e310bf1adb20/src/common.cu
