# Two-level accumulation: briefly use the imprecise FP8 PV MMA accumulator (Ada/Hopper), then move to FP32 registers (`fp8-promote-accumulate-fp32`)

- Category: `low-precision-training`
- Bottleneck: `numerical-drift`
- Repositories: 2

Also known as: Promote wgmma FP8 accumulation (limited precision) to CUDA-core FP32 registers every K block, multiplying scales while accumulating / Use the inaccurate accumulator of the FP8 PV MMA (Ada/Hopper) only briefly and move to an FP32 register - 2-stage accumulation (pv_accum_dtype='fp32+fp16'/'fp32+fp32')

## Cases

### [deepseek-ai/DeepGEMM](../../analyses/deepseek-ai__DeepGEMM.md)

- Evidence: [deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh · final_accum / shifted_accum](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh)
- Use in training: Fix insufficient accumulation precision in low-precision matmul by accumulating short spans then moving to high-precision registers
- Pitfalls: If the promotion step does not overlap wgmma, tensor cores idle — designed so two consumer warpgroups alternate promotion (estimate)
- Pitfalls: Needs 2x accumulator registers (accum + final_accum) → reallocate consumer registers to 232/248

```
float accum[WGMMA::kNumAccum], final_accum[WGMMA::kNumAccum * (BLOCK_M / WAVE_BLOCK_M)] = {0};
WGMMA::wgmma(a_desc, b_desc, accum, k);  ...  ptx::warpgroup_wait<0>();
float scale_0_0 = scale_a_0 * scale_b_0, scale_1_0 = scale_a_1 * scale_b_0;
shifted_accum[i * 4 + 0] += (predicate ? scale_0_0 : scale_0_1) * accum[i * 4 + 0];
```

### [thu-ml/SageAttention](../../analyses/thu-ml__SageAttention.md)

- Evidence: [sageattention/core.py · sageattn (pv_accum_dtype branch)](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py), [csrc/qattn/qk_int_sv_f8_cuda_sm89.cuh · qk_int_sv_f8_attn_kernel (use_inst_buffer, RO)](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/qk_int_sv_f8_cuda_sm89.cuh)
- Use in training: In FP8 training GEMMs, check the hardware accumulation precision and promote to FP32 periodically if insufficient
- Pitfalls: FP8 MMA accumulator precision differs by architecture (sm120 is exact) so a branch is needed

```
# sm120 has accurate fp32 accumulator for fp8 mma
pv_accum_dtype="fp32+fp16"   # sm89 - accumulate over a short span, then to FP32
```

