# 직교(무작위 아다마르) 회전으로 은닉 상태의 이상치를 퍼뜨려 저비트 양자화 오차를 줄임 — 오프라인 회전은 가중치에 흡수, 일부는 온라인 FWHT (`hadamard-rotation-incoherence`)

- 분류: `quantization`
- 병목: `compute-bound`, `numerical-drift`
- 사용 저장소: 6개

다른 이름: NVFP4 입력·기울기 양자화 전 16x16 무작위 아다마르 변환으로 이상치 평탄화(양자화와 융합한 RHT-cast-swizzle 커널) / SpinQuant·QuIP 회전 수정자(정규화 매핑 후 회전 흡수) / Wgrad GEMM 입력에만 고정 랜덤 부호 16x16 하다마드(모든 층 공유) / 무작위 부호 벡터 SU·SV x 아다마르로 W·H 를 양쪽에서 회전(RHT)해 비일관성 확보, 역변환은 추론 시 고속 아다마르 / 인덱서 q/k 를 FP8 로 양자화하기 전에 하다마드 변환으로 이상치 분산 / 직교(무작위 아다마르) 회전으로 은닉 상태의 이상치를 퍼뜨려 저비트 양자화 오차를 줄임 — 오프라인 회전은 가중치에 흡수, 일부는 온라인 FWHT

## 사례

### [Cornell-RelaxML/quip-sharp](../../analyses/Cornell-RelaxML__quip-sharp.md)

- 근거: [lib/algo/quip.py · incoherence_preprocess / RHT_W / RHT_H](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/algo/quip.py)
- 학습에 쓰는 법: 저비트 정책 배포 전 비일관성 처리로 이상치 영향을 제거
- 함정: 회전 전에 diag(H)/diag(WᵀW) 의 4제곱근으로 W·H 를 대각 재스케일(rescale_WH)해 프록시 손실을 줄이는 선택지
- 함정: 2의 거듭제곱이 아닌 차원은 kron(버터플라이) 모드 대안

```
SU = (torch.randn(n, device=device).sign() + 1e-5).sign().to(dtype_)
Hr = RHT_H(Hr, SU)
Wr = RHT_W(Wr, SU, SV)
def RHT_W(W, SU, SV): return utils.matmul_hadUt(utils.matmul_hadUt(W.T * SV).T * SU)
```

### [NVIDIA/TransformerEngine](../../analyses/NVIDIA__TransformerEngine.md)

- 근거: [transformer_engine/common/recipe/__init__.py · NVFP4BlockScaling (disable_rht)](https://github.com/NVIDIA/TransformerEngine/blob/4885d2cd3ad9074230e30abdb618a3aaedd57a48/transformer_engine/common/recipe/__init__.py), [benchmarks/benchmark_rht_cast_swizzle_fusion.py · run_shape](https://github.com/NVIDIA/TransformerEngine/blob/4885d2cd3ad9074230e30abdb618a3aaedd57a48/benchmarks/benchmark_rht_cast_swizzle_fusion.py)
- 학습에 쓰는 법: 저정밀 학습에서도 회전은 양자화 커널에 융합하면 거의 공짜

### [deepseek-ai/DeepSeek-V3.2-Exp](../../analyses/deepseek-ai__DeepSeek-V3.2-Exp.md)

- 근거: [inference/model.py · rotate_activation](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/87e509a2e5a100d221c97df52c6e8be7835f0057/inference/model.py)
- 학습에 쓰는 법: 저정밀 점수 계산 전 회전으로 오차 감소.

### [ref/nvidia](../../analyses/ref__nvidia.md)

- 근거: [https://arxiv.org/html/2509.25149v2 · Random Hadamard transform](https://github.com/ref/nvidia/blob/0000000000000000000000000000000000000000/https://arxiv.org/html/2509.25149v2)
- 학습에 쓰는 법: FP4 기울기 이상치 분산.

### [spcl/QuaRot](../../analyses/spcl__QuaRot.md)

- 근거: [fake_quant/rotation_utils.py · rotate_attention_inputs / rotate_mlp_output / get_orthogonal_matrix](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/rotation_utils.py), [quarot/nn/hadamard.py · OnlineHadamard](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/nn/hadamard.py)
- 학습에 쓰는 법: FP8/INT4 로 정책망을 돌리거나 저정밀 학습에서 활성 이상치가 문제일 때, 출력 불변 직교 회전을 먼저 넣는다
- 함정: 회전이 정규화와 교환되려면 RMSNorm 스케일을 먼저 Linear 에 접고(fuse_layer_norms) LayerNorm 은 평균을 Linear 로 구워야 함(bake_mean_into_linear)
- 함정: 2의 거듭제곱이 아닌 차원은 아다마르 K(12·20·28 등) x 2^n 분해(get_hadK) 필요
- 함정: 회전 가중치 계산은 float64 로 해서 누적 오차 방지

```
W.weight.data = torch.matmul(W_, Q)          # 입력 쪽 Linear: W Q
W.weight.data = torch.matmul(Q.T, W_)        # 출력 쪽 Linear: Qᵀ W (잔차 흐름 회전)
x = quarot.functional.matmul_hadU_cuda(x, self.had_rem_dim, self.rem_dim)  # 온라인 아다마르
```

### [vllm-project/llm-compressor](../../analyses/vllm-project__llm-compressor.md)

- 근거: [src/llmcompressor/modifiers/transform/spinquant/base.py · SpinQuantModifier](https://github.com/vllm-project/llm-compressor/blob/3c8eed95b637159aa93d716eb859b8fb763c95b2/src/llmcompressor/modifiers/transform/spinquant/base.py)
- 학습에 쓰는 법: 회전 기반 저비트화를 레시피 조합으로

