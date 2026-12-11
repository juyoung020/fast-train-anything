# dynamicslab/pysindy

## 개요
데이터에서 희소 비선형 동역학 방정식을 찾는 SINDy 의 표준 파이썬 구현. 성능 공학보다 "작은 기호 모델로 비싼 시뮬을 대체"하는 수학적 도구. relevance: partial.

## 속도 주장
없음.

## 기법
1. **STLSQ** (sequential-thresholded-least-squares, 신규) — `optimizers/stlsq.py`: 릿지 → 임계 → 재회귀, 지지집합 불변이면 종료(`_no_change`).
2. **비편향 재적합** (unbias-refit, 신규) — `optimizers/base.py` `_unbias`.
3. **약형식** (weak-form-integration-by-parts, 신규) — `_weak.py`: 부분적분으로 미분을 시험함수에.
4. **배깅 앙상블** (bagging-ensemble-sparse-regression, 신규) — `EnsembleOptimizer`.
5. **MIOSR 웜스타트** (miqp-warm-start, 신규) — Gurobi MIQP `warm_start`.

## 반면교사
- LinAlgWarning 시 alpha 2배 자동 증가: 조용한 모델 변경.

## 출처
- https://github.com/dynamicslab/pysindy/blob/c4421fcec275c8f4cc5c1e93bebb961b212067ae/pysindy/optimizers/stlsq.py
- https://github.com/dynamicslab/pysindy/blob/c4421fcec275c8f4cc5c1e93bebb961b212067ae/pysindy/optimizers/base.py
- https://github.com/dynamicslab/pysindy/blob/c4421fcec275c8f4cc5c1e93bebb961b212067ae/pysindy/_weak.py
- https://github.com/dynamicslab/pysindy/blob/c4421fcec275c8f4cc5c1e93bebb961b212067ae/pysindy/optimizers/miosr.py
