# MoE grouped GEMM in FP8: weights with 128×128 block scales (`fp8-fine-grained-block-scaling`)

- Category: `low-precision-training`
- Bottleneck: `compute-bound`, `memory-bandwidth`, `numerical-drift`, `tensor-core-underuse`
- Repositories: 3

Also known as: FP8 E4M3 GEMM with per-token 128-channel group scales for activations (amax/448) and 128x128 block scales for weights, multiplying a_s*b_s per K loop into FP32 accumulation (Triton) / FP8 GEMM with 1x128 (token x channel) block scales for A and 128x128 for B — scales loaded into smem together via TMA / MoE grouped GEMM in FP8 — weights with 128×128 block scales, activations with 1×128 tile scales, transposed quantization for backward padded to multiples of 128 per expert, all in one kernel

## Cases

### [InternLM/xtuner](../../analyses/InternLM__xtuner.md)

- Evidence: [xtuner/v1/float8/float8_gmm_tile_wise.py · fp8_gmm_weight_per_block_act_per_tile / weight_to_per_block_float8_dynamic](https://github.com/InternLM/xtuner/blob/81d29f6eba845158c16f8219a8e3777d07ea1bcc/xtuner/v1/float8/float8_gmm_tile_wise.py)
- Use in training: MoE expert GEMMs on FP8 tensor cores on Hopper+ — DeepSeek V3-style fine-grained scaling
- Pitfalls: scales computed by dividing amax promoted to fp64, then cast to fp32 — prevents scale underflow at small amax
- Pitfalls: transposed quantization must extend per-expert token counts to multiples of 128 for wgrad GEMM block alignment
- Pitfalls: only group_size 128 supported

```
x_fp8, x_scale = per_tile_quant(x)
(x_trans_quant_fp8, x_trans_quant_scale, ...) = trans_per_block_quant_expand_128x(x, tokens_per_expert, group_size=128, dtype=torch.float8_e4m3fn)
...
w_amax = w_amax.to(torch.float64)
w_scales = torch.clamp(w_amax, EPS) / torch.finfo(float8_dtype).max
```

### [deepseek-ai/DeepGEMM](../../analyses/deepseek-ai__DeepGEMM.md)

- Evidence: [deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh · sm90_fp8_gemm_1d2d_impl (smem_sfa, smem_sfb, tensor_map_sfa)](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh)
- Use in training: In FP8 training, localize outlier impact with block scales instead of per-tensor scales
- Pitfalls: SM90 uses FP32 scales, SM100 packs four UE8M0 into one int — format differs per architecture (README)
- Pitfalls: LHS scales must be TMA-aligned and in transposed layout; conversion and FP8 casting are fast only if the user fuses them into the preceding kernel

```
tma::copy<BLOCK_M, BLOCK_K, 0>(&tensor_map_sfa, &full_barrier, smem_sfa[stage_idx], ...);
full_barrier.arrive_and_expect_tx(SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE + SMEM_SFA_SIZE_PER_STAGE);
float scale_b_0 = ptx::ld_shared(smem_sfb + k_block_idx);
```

### [deepseek-ai/DeepSeek-V3](../../analyses/deepseek-ai__DeepSeek-V3.md)

- Evidence: [inference/kernel.py · act_quant_kernel, fp8_gemm_kernel](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/kernel.py)
- Use in training: Ground-truth reference implementation for FP8 training/inference (short Triton).
- Pitfalls: With scale_fmt=ue8m0, scales are rounded up to powers of two (ceil(log2)).

```
amax = tl.max(tl.abs(x)); amax = tl.maximum(amax, 1e-4)
s = amax / 448.
...
accumulator += tl.dot(a, b) * a_s[:, None] * b_s[None, :]
```

