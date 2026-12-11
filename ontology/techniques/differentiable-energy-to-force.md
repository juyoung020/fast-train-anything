# 에너지 함수만 쓰고 힘은 jax.grad 로 자동 생성 (`differentiable-energy-to-force`)

- 분류: `differentiation`
- 병목: `correctness-risk`, `developer-time`
- 사용 저장소: 1개

## 사례

### [jax-md/jax-md](../../analyses/jax-md__jax-md.md)

- 근거: [jax_md/quantity.py · force](https://github.com/jax-md/jax-md/blob/a279379b55110a9a9cb29957b9775ad7da8dbe90/jax_md/quantity.py)
- 학습에 쓰는 법: 대리 퍼텐셜·보상 기울기를 손 미분 없이
- 함정: 손으로 짠 힘 커널보다 메모리·연산 더 씀(역방향 그래프)

