# Bruce-Lee-LY/cuda_hgemm — Ampere tensor-core HGEMM step by step (WMMA vs mma PTX)

## Overview
FP16 HGEMM along two branches, the WMMA API and mma.sync PTX, built up as naive → base → bank-conflict removal (WMMA padding / PTX permutation) → cp.async → pg2s (global→smem double buffer) → ps2r (smem→register double buffer) → stage2/3/4 (multistage). Claims over 95% of cuBLAS at sizes 256~16384 (RTX 3090, A100, A6000). FP16 accumulation, however.

## Speed claims
| Claim | Condition |
|---|---|
| 95% or more of cuBLAS, exceeds it at some sizes | 256~16384, FP16 input/output/accumulation |

## Techniques (in register/memory hierarchy order)
1. **multistage-async-copy-pipeline**: 16B per thread `cp.async.cg ... L2::128B` (bypasses L1 + L2 128B prefetch), K_STAGE=3 ring, commit_group/wait_group.
2. **smem-swizzle-bank-conflict**: with smem rows of 32 halves (64B), the 16B chunk position is permuted by row number, so ldmatrix 8-row reads hit different banks. The WMMA version uses padding.
3. **tensor-core-mma-fragments**: `ldmatrix.x4.m8n8.b16` + `mma.sync.m16n8k16`. Block 256x128, warp 64x64, 4x8 mma tiles per warp, accumulator RC[4][8][2] (uint32 = half2).
4. **register-double-buffer-ps2r**: two stages RA/RB[reg_load_idx].
5. **serpentine-mma-order**: `j_s = (i%2) ? (N-j-1) : j`, the README's "Right Left Right Left".
6. **l2-tile-rasterization-swizzle**: grid(16, M/256, N/(128·16)), row direction reversed on even/odd z.

## Anti-patterns
The FP16-accumulate kernel is compared against cuBLAS with FP32 accumulation. For training use it must be re-measured with the `.f32` accumulation version.

## Use in training
The upper-bound structure achievable without Hopper-only TMA/wgmma when writing BF16/FP16 policy-network GEMMs directly on Ampere consumer GPUs (30xx, A6000).

## Sources
- https://github.com/Bruce-Lee-LY/cuda_hgemm/blob/0d26c2e4415ab0d0af5a6bfae301275c608d46b4/src/mma/mma_async_stage3.cu
- https://github.com/Bruce-Lee-LY/cuda_hgemm/blob/0d26c2e4415ab0d0af5a6bfae301275c608d46b4/src/common/ptx.h
- https://github.com/Bruce-Lee-LY/cuda_hgemm/blob/0d26c2e4415ab0d0af5a6bfae301275c608d46b4/README.md
