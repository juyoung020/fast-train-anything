# 연산 그래프에서 LayerNorm·GELU·Attention·MatMul+Add·Conv+활성화 부분 그래프를 패턴 매칭해 융합 커널 하나로 치환 (`pattern-match-subgraph-fusion`)

- 분류: `kernel-fusion`
- 병목: `launch-overhead`, `memory-bandwidth`, `memory-roundtrip`
- 사용 저장소: 3개

다른 이름: permute 뒤 bmm/gemm 을 전치 레이아웃 GEMM 하나로 흡수하는 등 그래프 패턴 융합 / 그래프 패턴 매칭으로 Conv+BatchNorm 가중치 접기, 활성화·MatMul+Add·Sigmoid*Mul 융합 / 연산 그래프에서 LayerNorm·GELU·Attention·MatMul+Add·Conv+활성화 부분 그래프를 패턴 매칭해 융합 커널 하나로 치환

## 사례

### [facebookincubator/AITemplate](../../analyses/facebookincubator__AITemplate.md)

- 근거: [python/aitemplate/compiler/transform/fuse_permute_bmm_and_gemm.py · fuse_permute_bmm_and_gemm](https://github.com/facebookincubator/AITemplate/blob/42a765e0b530230bd9e2cd37c03200ac4aace2e8/python/aitemplate/compiler/transform/fuse_permute_bmm_and_gemm.py), [python/aitemplate/compiler/transform/fuse_ops.py · fuse_ops](https://github.com/facebookincubator/AITemplate/blob/42a765e0b530230bd9e2cd37c03200ac4aace2e8/python/aitemplate/compiler/transform/fuse_ops.py)
- 학습에 쓰는 법: 어텐션의 transpose+matmul 을 레이아웃 지정 GEMM 하나로

### [microsoft/onnxruntime](../../analyses/microsoft__onnxruntime.md)

- 근거: [onnxruntime/core/optimizer/layer_norm_fusion.cc · LayerNormFusion::ApplyImpl](https://github.com/microsoft/onnxruntime/blob/f10bb94f27576067e79483470d63ffd8eaabc1df/onnxruntime/core/optimizer/layer_norm_fusion.cc), [onnxruntime/core/optimizer/gelu_fusion.cc · GeluFusion](https://github.com/microsoft/onnxruntime/blob/f10bb94f27576067e79483470d63ffd8eaabc1df/onnxruntime/core/optimizer/gelu_fusion.cc), [onnxruntime/core/optimizer/attention_fusion.cc · AttentionFusion](https://github.com/microsoft/onnxruntime/blob/f10bb94f27576067e79483470d63ffd8eaabc1df/onnxruntime/core/optimizer/attention_fusion.cc)
- 학습에 쓰는 법: 학습한 정책을 ONNX 로 내보내 CPU/엣지 추론할 때 최적화 수준(ORT_ENABLE_ALL)과 결과 그래프를 확인
- 함정: 내보내기 방식이 바뀌어 그래프 모양이 조금만 달라도 패턴이 안 맞아 융합이 조용히 빠짐 — 최적화 후 그래프를 저장해 확인

### [onera/acetone](../../analyses/onera__acetone.md)

- 근거: [src/acetone_nnet/pattern_matching/patterns/FuseConvBatchNorm.py · alpha = scale[z] / np.sqrt(var[z] + epsilon)](https://github.com/onera/acetone/blob/bc1c2c6063d7cd82c0c46147f15e9424ee846cb8/src/acetone_nnet/pattern_matching/patterns/FuseConvBatchNorm.py), [src/acetone_nnet/pattern_matching/PatternMatcher.py · match](https://github.com/onera/acetone/blob/bc1c2c6063d7cd82c0c46147f15e9424ee846cb8/src/acetone_nnet/pattern_matching/PatternMatcher.py)
- 학습에 쓰는 법: 정규화 층을 가중치에 접어 넣고 활성화를 앞 층에 합쳐 추론 시 중간 텐서 왕복을 줄인다
- 함정: BN 접기는 부동소수 연산 순서를 바꿔 원본과 비트 일치가 깨질 수 있음(그래서 optimization 플래그로 선택)

```
alpha = scale[z] / np.sqrt(var[z] + epsilon)
weights[z, :, :, :] = alpha * weights[z, :, :, :]
biases[z] = alpha * biases[z] + B
```

