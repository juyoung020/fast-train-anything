# ekondis/mixbench

## Overview
A measured roofline benchmark. A single template kernel is instantiated with 0…N compute repetitions to sweep intensity.

## Techniques
- `roofline-analysis`: GFLOP/s and GB/s per intensity → knee point.
- `compile-time-intensity-sweep`:
```cuda
T tmps[granularity];  // 8 independent register chains (ILP)
tmps[j] = g_data[idx+j*stride+k*big_stride];   // stride=blockDim → coalesced
#pragma unroll TemperateUnroll ? 4 : 128
for(int i=0;i<compute_iterations;i++) tmps[j] = mad(tmps[j], tmps[j], seed);
if( equal(sum, conv_int<T>(-1)) ) g_data[...] = sum;  // prevent DCE
```
half2 `__hfma2`, fp64, int.

## Use in training
Measure the per-GPU knee point once, and judge the bound from the kernel's FLOP/B.

## Sources
- https://github.com/ekondis/mixbench/blob/e08a88bd367a1309f0c052dbfa40f02e659f49d2/mixbench-cuda/mix_kernels_cuda.cu
- https://github.com/ekondis/mixbench/blob/e08a88bd367a1309f0c052dbfa40f02e659f49d2/README.md
