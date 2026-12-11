# 데이터 배깅·라이브러리 앙상블로 희소 모델 강건화 (`bagging-ensemble-sparse-regression`)

- 분류: `verification`
- 병목: `correctness-risk`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [dynamicslab/pysindy](../../analyses/dynamicslab__pysindy.md)

- 근거: [pysindy/optimizers/base.py · EnsembleOptimizer](https://github.com/dynamicslab/pysindy/blob/c4421fcec275c8f4cc5c1e93bebb961b212067ae/pysindy/optimizers/base.py)
- 학습에 쓰는 법: 식별된 항의 포함 확률로 불확실성을 보고 대리모델 신뢰도를 판단한다.
- 함정: 앙상블 수만큼 회귀 비용 증가

