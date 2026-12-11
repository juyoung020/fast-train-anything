# 활성은 토큰당 128채널 그룹 스케일(amax/448), 가중치는 128x128 블록 스케일로 FP8 E4M3 GEMM, K 루프마다 a_s*b_s 를 곱해 FP32 누적(Triton) (`fp8-fine-grained-block-scaling`)

- 분류: `low-precision-training`
- 병목: `compute-bound`, `memory-bandwidth`, `numerical-drift`, `tensor-core-underuse`
- 사용 저장소: 3개

다른 이름: FP8 GEMM 을 A 는 1x128(토큰×채널), B 는 128x128 블록 스케일로 — 스케일은 TMA 로 smem 에 함께 적재 / MoE grouped GEMM 을 FP8 로 — 가중치는 128×128 블록 스케일, 활성은 1×128 타일 스케일, 역전파용 전치 양자화를 전문가별 128 배수로 패딩하며 한 커널에서 수행 / 활성은 토큰당 128채널 그룹 스케일(amax/448), 가중치는 128x128 블록 스케일로 FP8 E4M3 GEMM, K 루프마다 a_s*b_s 를 곱해 FP32 누적(Triton)

## 사례

### [InternLM/xtuner](../../analyses/InternLM__xtuner.md)

- 근거: [xtuner/v1/float8/float8_gmm_tile_wise.py · fp8_gmm_weight_per_block_act_per_tile / weight_to_per_block_float8_dynamic](https://github.com/InternLM/xtuner/blob/81d29f6eba845158c16f8219a8e3777d07ea1bcc/xtuner/v1/float8/float8_gmm_tile_wise.py)
- 학습에 쓰는 법: Hopper 이상에서 MoE 전문가 GEMM 을 FP8 텐서코어로 — DeepSeek V3 식 미세 단위 스케일링
- 함정: 스케일은 amax 를 fp64 로 올려 나눈 뒤 fp32 로 — 작은 amax 에서 스케일 언더플로 방지
- 함정: 전치 양자화는 전문가별 토큰 수를 128 배수로 확장해야 wgrad GEMM 블록 정렬이 맞음
- 함정: group_size 128 만 지원

```
x_fp8, x_scale = per_tile_quant(x)
(x_trans_quant_fp8, x_trans_quant_scale, ...) = trans_per_block_quant_expand_128x(x, tokens_per_expert, group_size=128, dtype=torch.float8_e4m3fn)
...
w_amax = w_amax.to(torch.float64)
w_scales = torch.clamp(w_amax, EPS) / torch.finfo(float8_dtype).max
```

### [deepseek-ai/DeepGEMM](../../analyses/deepseek-ai__DeepGEMM.md)

- 근거: [deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh · sm90_fp8_gemm_1d2d_impl (smem_sfa, smem_sfb, tensor_map_sfa)](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/deep_gemm/include/deep_gemm/impls/sm90_fp8_gemm_1d2d.cuh)
- 학습에 쓰는 법: FP8 학습에서 텐서 단위 스케일 대신 블록 스케일로 이상치 영향을 국소화
- 함정: SM90 은 FP32 스케일, SM100 은 UE8M0 4개를 int 하나에 패킹 — 형식이 아키텍처마다 다름(README)
- 함정: LHS 스케일은 TMA 정렬·전치 레이아웃이어야 함, 변환·FP8 캐스팅은 사용자가 앞 커널에 융합해야 빠름

```
tma::copy<BLOCK_M, BLOCK_K, 0>(&tensor_map_sfa, &full_barrier, smem_sfa[stage_idx], ...);
full_barrier.arrive_and_expect_tx(SMEM_A_SIZE_PER_STAGE + SMEM_B_SIZE_PER_STAGE + SMEM_SFA_SIZE_PER_STAGE);
float scale_b_0 = ptx::ld_shared(smem_sfb + k_block_idx);
```

### [deepseek-ai/DeepSeek-V3](../../analyses/deepseek-ai__DeepSeek-V3.md)

- 근거: [inference/kernel.py · act_quant_kernel, fp8_gemm_kernel](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/kernel.py)
- 학습에 쓰는 법: FP8 학습·추론의 정답 기준 구현(짧은 Triton).
- 함정: scale_fmt=ue8m0 이면 스케일을 2의 거듭제곱으로 올림(ceil(log2)).

```
amax = tl.max(tl.abs(x)); amax = tl.maximum(amax, 1e-4)
s = amax / 448.
...
accumulator += tl.dot(a, b) * a_s[:, None] * b_s[None, :]
```

