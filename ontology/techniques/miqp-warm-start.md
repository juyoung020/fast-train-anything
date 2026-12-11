# 혼합정수 최적 부분집합 선택(MIOSR)을 이전 계수로 웜스타트 (`miqp-warm-start`)

- 분류: `warm-start-continuation`
- 병목: `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [dynamicslab/pysindy](../../analyses/dynamicslab__pysindy.md)

- 근거: [pysindy/optimizers/miosr.py · MIOSR._make_model(warm_start)](https://github.com/dynamicslab/pysindy/blob/c4421fcec275c8f4cc5c1e93bebb961b212067ae/pysindy/optimizers/miosr.py)
- 학습에 쓰는 법: 희소도 k 를 바꿔 가며 반복 풀이 시 이전 해로 분기한정 탐색을 줄인다.
- 함정: gurobipy 상용 솔버 필요, 시간 제한으로 최적성 증명 중단 가능

