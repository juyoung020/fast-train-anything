# deepseek-ai/DeepSelect — TopK for DSA and samplers

## Overview
2~20x over torch.topk (README, in terms of effective memory bandwidth). bf16 indexer (centered on topk=512), fp32 sampler (vocab ~128K).

## Algorithm (threshold-filter-radix-topk)
Start from threshold T=−∞, read blocks (B) in **random order**, append only elements above T to the candidates, and when candidates ≥ k+B2, reduce to k with a shared-memory radix select and update T. The input is read exactly once as contiguous blocks. Expected extra work E[W] ≤ (1+k/B2)(k+B+B2)·H_m, and with B,B2=Θ(k) it is O(k log(N/k)). For k=512, B=B2=1024 is recommended.

## Register- and instruction-level tricks
- **One bitmask scan (bitmask-ffs-compaction)**: `set.gtu.s32.bf16x2` (compare two bf16, 16 bits 0xFFFF if true) → extract bytes with `prmt.b32 0x7531` → 4-bit nibbles with `dp4a.s32.s32` weights 0xF8FCFEFF → accumulate into the mask with `mad.lo.u32`. Then only hits are `st.shared.v2.u32` with `__ffs(mask)-1` and `mask &= mask-1`. Removes the double scan of count + write.
- **Integer addition as float (float-add-for-int-add)**: treat the bits of integers 0..2^22 as denormal floats and FADD, avoiding contention with comparison and bit operations on the integer pipe (mad has half the throughput of FFMA).
- NaN is handled as a hit with `.gtu`, so NaN is detected with `__syncthreads_or` → trap.
- Input via TMA (3~5 stages) + swizzled loads, 1024B-aligned shared memory.
- Small batches and wave quantization: split rows over a cluster of 16 CTAs, then CTA0 merges (thread-block-cluster-launch).
- Per-combination instance files (maxtopk, threads, occupancy, B, B2, TMA stages) + `__launch_bounds__(N, occ, 1)`.

## Pitfalls
topk ≤ 4096, vocab < 2^23, input row stride alignment required, no guarantee on the order of tied indices, sorted_index/return_value cost.

## Sources
- https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/docs/DeepSelect-deep-dive.md
- https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh
- https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3/topk_select.cuh
