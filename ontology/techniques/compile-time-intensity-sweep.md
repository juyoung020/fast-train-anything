# Bake op repetitions, elements per thread and fusion level as template constants and instantiate one kernel per intensity (fully unrolled, independent register chains) (`compile-time-intensity-sweep`)

- Category: `registers-occupancy`
- Bottleneck: `instruction-throughput`, `latency-bound`
- Repositories: 1

Also known as: Hard-code iteration count, elements per thread and fusion degree as template constants, instantiating a kernel per intensity (full unroll, independent register chains)

## Cases

### [ekondis/mixbench](../../analyses/ekondis__mixbench.md)

- Evidence: [mixbench-cuda/mix_kernels_cuda.cu · benchmark_func<T, blockdim, granularity, fusion_degree, compute_iterations, TemperateUnroll>](https://github.com/ekondis/mixbench/blob/e08a88bd367a1309f0c052dbfa40f02e659f49d2/mixbench-cuda/mix_kernels_cuda.cu)
- Use in training: In kernel microbenchmarks, confirm near-peak FLOP/s with multiple independent accumulators + full unroll and compare to real kernels
- Pitfalls: If results are unused the compiler removes the computation → kept alive via a never-executed conditional store
- Pitfalls: half2 gets 2x throughput via __hfma2, sm_53+ only

```
#define ELEMENTS_PER_THREAD (8)
#define FUSION_DEGREE (4)
T tmps[granularity];                       // 8 independent accumulator registers → ILP
tmps[j] = g_data[idx+j*stride+k*big_stride];   // stride=blockSize for coalesced access
#pragma unroll TemperateUnroll ? 4 : 128
for(int i=0; i<compute_iterations; i++) tmps[j] = mad(tmps[j], tmps[j], seed);
if( equal(sum, conv_int<T>(-1)) ) g_data[idx+k*big_stride] = sum;   // never-executed store prevents DCE
```

