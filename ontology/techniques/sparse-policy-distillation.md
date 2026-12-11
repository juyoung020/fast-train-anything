# 학습된 신경망 정책을 희소 다항식 정책으로 증류(해석 가능·저비용 추론) (`sparse-policy-distillation`)

- 분류: `model-reduction`
- 병목: `compute-bound`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [nzolman/sindy-rl](../../analyses/nzolman__sindy-rl.md)

- 근거: [sindy_rl/sparse_policy/cart.py · 희소 정책 적합](https://github.com/nzolman/sindy-rl/blob/4b06a25f4175eb33c90f8c90a6c87dd14b81d8b4/sindy_rl/sparse_policy/cart.py), [sindy_rl/policy.py · 정책 클래스](https://github.com/nzolman/sindy-rl/blob/4b06a25f4175eb33c90f8c90a6c87dd14b81d8b4/sindy_rl/policy.py)
- 학습에 쓰는 법: 최종 정책을 몇 항짜리 다항식으로 줄여 임베디드 추론 비용을 낮춘다.

