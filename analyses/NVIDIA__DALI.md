# NVIDIA/DALI analysis

Commit f0763b404c0dcc223d2e4c23c298ee9b489251f0

## Overview
Operator-graph library that moves data loading and preprocessing to the GPU. Main goal: eliminate the CPU preprocessing bottleneck (decoding, augmentation) and GPU idle time.

## Techniques (from the viewpoint of reducing preprocessing and filling the GPU)
1. **GPU preprocessing (gpu-offload-preprocessing)**: hybrid decoder (host Huffman + GPU); the resize kernel does linear interpolation with one `__fmaf_rn(b-a, q, a)`, input through `__ldg` (read-only cache), and the channel count is unrolled when it is a template constant.
2. **Fused preprocessing kernel (fused-preprocess-kernel)**: slice+flip+normalize+permute+pad in one kernel.
3. **Prefetch queue (async-prefetch-overlap)**: default depth 2.
4. **Buffer reuse (grow-only-buffer-reuse)**: pinned and GPU allocation/free cause device synchronization, so only grow. The host shrink threshold is 0.9.
5. **Stream-aware memory pool (stream-aware-memory-pool)**: VMM-based, pre-allocation API. Turning the pool off gives a "dramatic drop".
6. **Thread pinning (thread-affinity-pinning)**: DALI_AFFINITY_MASK; spare threads go to CPUs near the GPU.
7. **Buffer presizing (per-op-buffer-presizing)**, **automatic stream assignment (auto-stream-assignment)**, **GDS/O_DIRECT chunks (direct-io-gds-chunking)**.

## Use in training
Pixel-observation RL and vision training: decode, resize and normalize in one GPU kernel, preallocate buffers and pools, pin loader threads, prefetch 2~4.

## Anti-patterns
Turning off the memory pool, turning off VMM (pessimistic synchronization of cudaFree).

## Sources
- https://github.com/NVIDIA/DALI/blob/f0763b404c0dcc223d2e4c23c298ee9b489251f0/docs/advanced_topics_performance_tuning.rst
- https://github.com/NVIDIA/DALI/blob/f0763b404c0dcc223d2e4c23c298ee9b489251f0/dali/kernels/imgproc/resample/bilinear_impl.cuh
- https://github.com/NVIDIA/DALI/blob/f0763b404c0dcc223d2e4c23c298ee9b489251f0/dali/pipeline/executor/executor2/stream_assignment.h
