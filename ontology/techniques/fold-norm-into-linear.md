# 정규화층의 채널 스케일(·편향)을 바로 뒤 Linear 가중치에 접어 넣어 실행 연산 제거 (`fold-norm-into-linear`)

- 분류: `kernel-fusion`
- 병목: `memory-roundtrip`, `numerical-drift`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [spcl/QuaRot](../../analyses/spcl__QuaRot.md)

- 근거: [fake_quant/rotation_utils.py · fuse_ln_linear / fuse_layer_norms](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/fake_quant/rotation_utils.py)
- 학습에 쓰는 법: 추론 전용 정책 그래프에서 정규화 스케일·관측 정규화 상수를 첫 Linear 에 접어 연산과 메모리 왕복을 줄인다
- 함정: 같은 정규화를 공유하는 q/k/v·gate/up 모두에 접어야 함

```
linear.weight.data = (W_ * layernorm.weight.double()).to(linear_dtype)
linear.bias.data = linear.bias.data.double() + torch.matmul(W_, layernorm.bias.double())
```

