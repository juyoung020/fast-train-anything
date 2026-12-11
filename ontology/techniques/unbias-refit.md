# 지지집합 확정 후 비정칙화 최소제곱으로 계수 편향 제거 (`unbias-refit`)

- 분류: `convergence-control`
- 병목: `numerical-drift`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [dynamicslab/pysindy](../../analyses/dynamicslab__pysindy.md)

- 근거: [pysindy/optimizers/base.py · BaseOptimizer._unbias](https://github.com/dynamicslab/pysindy/blob/c4421fcec275c8f4cc5c1e93bebb961b212067ae/pysindy/optimizers/base.py)
- 학습에 쓰는 법: 정칙화로 선택한 뒤 재적합해 예측 정확도를 회복한다(선택과 추정 분리).

