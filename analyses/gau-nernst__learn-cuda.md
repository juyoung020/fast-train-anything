# gau-nernst/learn-cuda — CUDA kernel learning log with step-by-step %SOL tables

## Overview
Reduction, softmax, matmul (SIMT, SM80 mma, SM100 tcgen05, SM120, CDNA3), flash attention, FP6, GEMV, and an LLM decode megakernel. Each folder's README has a "step → TFLOPS (%SOL)" table, so the effect of a single trick can be compared directly. Blog https://gau-nernst.github.io/tcgen05.

## Speed claims (excerpt)
| Target | Step | Value | Condition |
|---|---|---|---|
| SM80 matmul | v3 padding → v4 swizzle | A100 53.5% → 61.2% SOL | BF16 4096³ |
| SM80 matmul | v6 2-stage pipeline | A100 70.8% SOL (cuBLAS 78.3%) | |
| SM100 matmul | v1a 16B TMA → v2a 128B TMA | 256 → 699 TFLOPS | B200 |
| SM100 matmul | v3 pipeline 914 → v4 warp specialization 1054 → v5 2-SM 1170 → v6 persistent 1273 → v7c 1326 | cuBLAS 1359 | |
| attention | v1 68.2% → v2 swizzle 86.5% → v6 TMA 3-stage 96.97% SOL | 5090 400W | |
| sum | v2 tree 26.05us → v3 coarsening 15.36us | 4070Ti S | |
| softmax M=1,N=128256 | split 11.26us vs PyTorch 31.74us | | |
| decode | 838 tok/s vs vLLM 616 | 5090, Qwen3-0.6B | Not rigorous |

## Techniques
- **smem-swizzle-bank-conflict**: `col ^= (row % 8) / max(128/STRIDE, 1)` XOR in 16B units. Addresses are precomputed outside the loop.
- **multistage-async-copy-pipeline**: cp.async 2~4 stages, TMA 3 stages. The optimal number of stages changes with power and version.
- **tensor-core-mma-fragments**: ldmatrix.x4 + mma.m16n8k16, cvta 32-bit smem addresses.
- **warp-specialized-producer-consumer** (tcgen05): TMEM (128 lanes x 512 cols, 32-bit) accumulators; tcgen05.ld covers only 32 lanes per warp → the epilogue needs 4 warps. Rules for mbarrier arrival counts and tx counts are summarized.
- **persistent-tile-scheduler**: 148 → 128 blocks is +1.8% at 4096 and -3.5% at 8192: size dependent.
- **l1-no-allocate-epilogue**: +0.8%.
- **thread-coarsening**, **split-reduction-two-stage**: reduction and softmax.
- **persistent-megakernel-taskgraph**: M=1 MLP fused as GEMV, H200 62.6us → 11.7us.

## Verification and measurement
PyTorch comparison, %SOL reporting, ncu full set + source import, compute-sanitizer.

## Anti-patterns
The attention v4→v5 progression did not reproduce on the new system, so the table was rewritten. Optimization results must be recorded together with driver, CUDA and power.

## Use in training
- Batch-1 action-selection inference = a memory-bandwidth problem → GEMV fusion/megakernel.
- Large action-space softmax (small batch) → split-N.
- Reward reduction → coarsening gives most of the gain.

## Sources
- https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/02_matmul_sm80/README.md
- https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/02_matmul_sm80/common.h
- https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/02_matmul_sm100/README.md
- https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/07_attention/README.md
- https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/03_sum/README.md
- https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/04_softmax/README.md
- https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/12_megakernel/README.md
