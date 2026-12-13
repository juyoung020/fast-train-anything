# Maharshi-Pandya/cudacodes — step-by-step work log of softmax and SGEMV on a 1050Ti

## Overview
Two memory-bound operations were optimized step by step on a single cheap GPU (GTX 1050Ti).
- softmax: naive → online → smem reduction → shuffle → vectorization → block tile
- SGEMV: naive → coalesced warp → warp-block → float4

Judged by "% of theoretical bandwidth" instead of GFLOPS.

## Speed claims
| Target | Value | Baseline | Condition |
|---|---|---|---|
| softmax naive | 124.1 ms | | 1050Ti, 1024×32768 |
| softmax online | 88.1 ms | 1.39x over naive | same |
| softmax smem reduction | 6.61 ms | PyTorch 7.226 ms | same |
| SGEMV cuBLAS | 78.1 % of theoretical bandwidth | naive 14.46 % | 1050Ti |

## Techniques
1. Online softmax (online-softmax-flash-tiling): computes the max and sum in one pass, cutting input reads from 3 to 2.
2. Block partitioning + reduction (warp-shuffle-reduction): the biggest gain (88 → 6.6 ms) comes not from shuffle but from "the whole block reading one row in a coalesced way". After that, the smem tree is replaced with `__shfl_down_sync`.
3. float4 SGEMV (vectorized-128bit-loads): loads 4 elements at a time with `reinterpret_cast<float4*>(matd + bid*N)`.
4. Bandwidth % metric (effective-bandwidth-metric): since even cuBLAS reaches 78 %, the target is set at the measured memcpy ceiling.

## Anti-patterns
- `warpReduceMax` in `softmax/kernels/blocktiling_5.cu` has no return statement (undefined behavior). Bugs like this remain when there is no comparison test against a reference.
- In the measurement log, H2D 26 ms and D2H 37 ms are larger than the kernel's 6.6 ms. Preprocessing and postprocessing (transfers) dominate, so data must stay resident on the GPU.

Evidence: https://github.com/Maharshi-Pandya/cudacodes/blob/9a459b1007c68430c801389f4eaf31cf31b906a6/softmax/README.md
