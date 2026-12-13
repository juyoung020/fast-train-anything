# Dao-AILab/flash-attention analysis

## Overview
The official FlashAttention repository. FA2 (`csrc/`, Ampere), FA3 (`hopper/`, H100: TMA, wgmma, FP8), FA4 (`flash_attn/cute/`, CuTe DSL, Blackwell TMEM). A collection of tricks that compute exact attention in O(N) memory and maximize tensor-core utilization. Commit read: `b4a674a`.

## Speed claims
| Claim | Source | Condition |
|---|---|---|
| Training 3-5x, A100 225 TFLOP/s (MFU 72%) | README.md | Full GPT model, including fused layers |
| Memory savings of 10x (2K) and 20x (4K) | README.md | Versus standard attention |
| FA3 H100 FP16 figure | assets/flash3_fp16_fwd.png | No numbers in the text |

## Techniques
1. **Online softmax** (`hopper/softmax.h`): one FFMA + MUFU.EX2 via `exp2f(x*scale_log2 - max_scaled)`; row statistics via `quad_allreduce_` (4-thread shuffle). LSE is saved so that P is recomputed in the backward pass.
2. **Alternation between warp groups** (`mainloop_fwd_sm90_tma_gmma_ws.hpp::warp_scheduler_barrier_*`): named barriers enforce the order WG0 GEMM → WG1 GEMM, so one side uses the tensor cores while the other does softmax.
3. **Overlap within a warp group** (`fwd_step`):
   ```cpp
   // gemm0 for iter n_block, gemm1 for iter n_block + 1, and softmax for iter n_block.
   flash::gemm<true, -1>(tiled_mma_qk, tSrQ, tSrK(...), tSrS);
   flash::gemm<false, -1>(tiled_mma_pv, tOrP, tOrV(...), tOrO);
   warp_scheduler_barrier_arrive();
   warpgroup_wait<1>();   // wait only for QK; softmax runs while PV is in flight
   ```
   For headdim>128, because of register pressure, the O rescale is moved before the GEMM (`RescaleOBeforeGemm`).
4. **FP8**: wgmma FP8 supports K-major only, so V is transposed in smem with LDSM.T + byte permute + STSM, plus a register permute of P (`permute_Cregs_fp8`).
5. **FA4 exp2 emulation** (`cute/softmax.py::apply_exp2_convert`): at a ratio of `ex2_emu_freq`, some exp2 are computed with an FMA polynomial (`ex2_emulation_2`, two at a time). Spreads the load across the FMA pipe, since MUFU became the bottleneck on Blackwell.
6. **FA4 conditional rescale** (`update_row_max`, `rescale_threshold`): if the max increase is below a threshold, the O rescale is skipped. "Note [Low Precision Scaling]": P is scaled up by 2^max_offset to use the upper codes of the low-precision format, but beware of the saturation bug (#2716).
7. **Split-KV heuristic** (`heuristics.h::num_splits_heuristic`): the minimum number of splits that reaches 85% of the best efficiency. When the SMs are nearly full, split only if the KV heads exceed L2 (50MB). Combination in `flash_fwd_combine_kernel.h`.
8. **GQA packing** (`should_pack_gqa`): tile-fill efficiency comparison with a 0.9 threshold.
9. **LPT + L2 swizzle scheduler** (`tile_scheduler.hpp`): longest tiles first, in units of regions where K·V of 32MB fits in L2.
10. **Mask iteration split**: only blocks that need masking get the `mask_fn` and inf check.
11. **Backward recomputation + dQ FP32 accumulation** (`flash_bwd_*`), with a D=rowsum(dO∘O) precompute kernel.

## Verification and measurement
`tests/cute/test_flash_attn.py` etc.: compared against an FP32 reference, judging whether the error is within a multiple of the error of the PyTorch low-precision implementation. TFLOP/s via `benchmarks/`.

## Anti-patterns
- With low-precision P scaling combined with delayed max, top probabilities saturate and the output shrinks (#2716).
- Enabling the scheduler barrier in every configuration is a loss, so it is conditional (UseSchedulerBarrier).

## Use in training
- Transformer policies and world models use FA directly (the variable-length varlen API removes padding).
- Custom fused kernels: overlap of "issue GEMM asynchronously → elementwise ops → wait", shuffle reductions, and storing only statistics and recomputing.

## Sources
- https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/README.md
- https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp
- https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/hopper/softmax.h
- https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/hopper/heuristics.h
- https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/hopper/tile_scheduler.hpp
- https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/flash_attn/cute/softmax.py
- https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/flash_attn/cute/flash_fwd_sm100.py
