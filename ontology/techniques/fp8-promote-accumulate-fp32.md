# wgmma FP8 누산(정밀 제한)을 K 블록마다 CUDA 코어 FP32 레지스터로 승격하며 스케일 곱해 누적 (`fp8-promote-accumulate-fp32`)

- 분류: `low-precision-training`
- 병목: `numerical-drift`
- 사용 저장소: 2개

다른 이름: FP8 PV MMA 의 부정확 누산기(Ada/Hopper)를 짧게 쓰고 FP32 레지스터로 옮기는 2단 누산(pv_accum_dtype='fp32+fp16'/'fp32+fp32') / wgmma FP8 누산(정밀 제한)을 K 블록마다 CUDA 코어 FP32 레지스터로 승격하며 스케일 곱해 누적

## 사례

### [deepseek-ai/DeepGEMM](../../analyses/deepseek-ai__DeepGEMM.md)

- 근거: [deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh · final_accum / shifted_accum](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh)
- 학습에 쓰는 법: 저정밀 행렬곱의 누산 정밀도 부족은 짧은 구간 누산 후 고정밀 레지스터로 옮겨 해결
- 함정: 승격 단계가 wgmma 와 겹치지 않으면 텐서코어가 논다 — 두 소비자 워프그룹이 번갈아 승격하도록 설계(추정:)
- 함정: 누산 레지스터가 2배(accum + final_accum) 필요 → 소비자 레지스터 232/248 로 재할당

```
float accum[WGMMA::kNumAccum], final_accum[WGMMA::kNumAccum * (BLOCK_M / WAVE_BLOCK_M)] = {0};
WGMMA::wgmma(a_desc, b_desc, accum, k);  ...  ptx::warpgroup_wait<0>();
float scale_0_0 = scale_a_0 * scale_b_0, scale_1_0 = scale_a_1 * scale_b_0;
shifted_accum[i * 4 + 0] += (predicate ? scale_0_0 : scale_0_1) * accum[i * 4 + 0];
```

### [thu-ml/SageAttention](../../analyses/thu-ml__SageAttention.md)

- 근거: [sageattention/core.py · sageattn (pv_accum_dtype 분기)](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py), [csrc/qattn/qk_int_sv_f8_cuda_sm89.cuh · qk_int_sv_f8_attn_kernel (use_inst_buffer, RO)](https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/qk_int_sv_f8_cuda_sm89.cuh)
- 학습에 쓰는 법: FP8 학습 GEMM 에서 하드웨어 누산 정밀도를 확인하고 부족하면 주기적 FP32 승격
- 함정: 아키텍처마다 FP8 MMA 누산기 정밀도가 달라(sm120 은 정확) 분기 필요

```
# sm120 has accurate fp32 accumulator for fp8 mma
pv_accum_dtype="fp32+fp16"   # sm89: 짧은 구간 누산 후 FP32 로
```

