# 모든 확률적 진입점에 seed, 고정 seed 면 비트 재현 (`seeded-bit-reproducible-stochastic`)

- 분류: `verification`
- 병목: `correctness-risk`, `measurement-error`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [alphabench/aeroid](../../analyses/alphabench__aeroid.md)

- 근거: [README.md · Determinism and Honesty](https://github.com/alphabench/aeroid/blob/3c876ee2068a672536b16abb009cce8c2c55052f/README.md)
- 학습에 쓰는 법: 몬테카를로·MCMC·설계 최적화·합성 데이터에 seed 를 강제해 회귀 비교가 가능하게 한다.

