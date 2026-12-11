# the-dual-space/pysurrogate

## 개요
Kriging(DACE), KPLS, RBF, SVR, KNN, 숲, DeepKernelGP 등 대리모델을 fit/predict/refit 계약으로 통일. 자체 Problem/Optimizer(LBFGS, PatternSearch, Boxmin, Adam, Restart)와 모델 선택·지형 분석. relevance: partial.

## 속도 주장
없음.

## 기법
1. **하이퍼파라미터 후보 일괄 평가** (`src/pysurrogate/dace/fit.py::batch_obj_grad`): (J,n,n) 상관 텐서 → 일괄 Cholesky/GLS. J번의 파이썬 fit 대신 LAPACK 한 세트. 학습: HPO 후보 배치 평가.
2. **일괄 먼저, 실패 시 조각별** (`_cholesky_batch`): 비양정치 조각만 infeasible 마스크.
3. **불가능 = 무한대 목적** (`DaceFitError`): 탐색 중단 대신 나쁜 점수. 숨은 nugget 자동 수리 금지.
4. **선별 후 연마** (`optimizer/restart.py::Restart`): LHS 64점을 싼 목적만으로 순위→상위 8개만 L-BFGS. 선별엔 `with_grad=False`로 Rinv·미분·trace 생략.
5. **불변량 호이스팅**: theta 무관 성분 차이 D 를 한 번만.
6. **(10+n)·eps 지터 + rcond 검사**.
7. **지역 RNG**: 분할마다 지역 생성기.

## 반면교사
- 검증 early stopping 을 다중 시작 탐색과 섞으면 patience 가 엉뚱하게 걸림 → HeldOut 은 단일 웜스타트 하강만(`dace/selection.py` 주석).

## 출처
- https://github.com/the-dual-space/pysurrogate/blob/1c8b257b2b01f0a9cd473aa3d649cbbf04b49784/src/pysurrogate/dace/fit.py
- https://github.com/the-dual-space/pysurrogate/blob/1c8b257b2b01f0a9cd473aa3d649cbbf04b49784/src/pysurrogate/optimizer/restart.py
- https://github.com/the-dual-space/pysurrogate/blob/1c8b257b2b01f0a9cd473aa3d649cbbf04b49784/src/pysurrogate/dace/selection.py
- https://github.com/the-dual-space/pysurrogate/blob/1c8b257b2b01f0a9cd473aa3d649cbbf04b49784/src/pysurrogate/core/partitioning.py
