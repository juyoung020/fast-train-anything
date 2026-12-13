# NVIDIA/cuda-samples analysis

## Overview
Official CUDA samples. Only those relevant to training speed were selected (reduction, atomics, allocation, graphs, async copies). Commit read: `0ec046d`.

## Speed claims
No quantitative claims in the README.

## Techniques
1. **reduce6/7**: pre-sum in registers with a grid stride, then warp shuffle; the nIsPow2 template removes boundary checks
2. **Single-pass grid reduction**: __threadfence + atomicInc ticket, and only the last block sums (removes the second kernel and synchronization)
3. **Warp-aggregated atomics**: only one representative of coalesced_threads does atomicAdd, distributed with shfl
4. **Stream-ordered allocation**: cudaMallocAsync/FreeAsync + pool threshold
5. **CUDA graphs**, **memcpy_async multistage pipeline**

## Verification
Each sample compares against the CPU result and prints PASSED.

## Sources
- https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu
- https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction_kernel.cuh
- https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu
- https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/2_Concepts_and_Techniques/streamOrderedAllocation/streamOrderedAllocation.cu
- https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_capture.cu
- https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu
