# 마이크로배치 간 기울기 누적과 FSDP reduce-scatter 를 FP32 로 (`fp32-grad-reduce`)

- 분류: `precision`
- 병목: `numerical-drift`
- 사용 저장소: 1개

## 사례

### [ref/meta](../../analyses/ref__meta.md)

- 근거: [https://arxiv.org/abs/2407.21783 · 3.3.2 Numerical stability](https://github.com/ref/meta/blob/0000000000000000000000000000000000000000/https://arxiv.org/abs/2407.21783)
- 학습에 쓰는 법: 대규모 DP 에서 bf16 누적 오차 방지.

