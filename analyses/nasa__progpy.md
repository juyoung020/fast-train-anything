# nasa/progpy — 예지(잔여수명) 프레임워크 (relevance: partial)

## 개요
물리 모델(배터리, 펌프, 밸브 등)을 이벤트 임계까지 시뮬한다(`simulate_to_threshold`). 그 위에 칼만·입자 필터, 몬테카를로·무향 변환 예측, DMD·LSTM·PCE 대리모델을 얹었다. 속도 수치는 없다.

## 기법
1. **지연 후처리** (`sim_result.py::LazySimResult`): 시뮬 중에는 상태만 저장한다. 출력과 이벤트 상태는 접근할 때 `fcn(x)`로 계산해 캐시한다.
2. **저장 주기 분리**: `save_freq`와 `save_pts`에서만 기록한다. 적분 dt와는 별개다.
3. **복사 없는 누적**: `extend(..., _copy=False)`.
4. **배열 위의 dict API** (`DictLikeMatrixWrapper`): 키로 접근할 수 있지만, 잡음 같은 연산은 `.matrix`에 벡터로 적용한다.
5. **DMD 대리모델** (`data_models/dmd.py`): `pinv`로 A를 적합해 선형 대리모델을 만든다.

## 반면교사
- 몬테카를로 예측의 기본 경로는 샘플마다 파이썬 while 루프를 돌고 `deepcopy(params)`를 한다(`predictors/monte_carlo.py`).

## 학습에 쓰는 법
- 롤아웃 로그와 지표 변환은 원시 상태만 쌓아 두고 필요할 때 계산한다.
- 기록 주기는 학습이 필요로 하는 만큼으로 줄인다.
- MC 롤아웃은 샘플 축으로 벡터화한다.
- 비싼 모델은 DMD 같은 선형 대리모델로 바꾼다.

## 출처
- https://github.com/nasa/progpy/blob/69d625fff76f554f83b43f4f3cc55d6b59eb0f0f/src/progpy/sim_result.py
- https://github.com/nasa/progpy/blob/69d625fff76f554f83b43f4f3cc55d6b59eb0f0f/src/progpy/predictors/monte_carlo.py
- https://github.com/nasa/progpy/blob/69d625fff76f554f83b43f4f3cc55d6b59eb0f0f/src/progpy/prognostics_model.py
- https://github.com/nasa/progpy/blob/69d625fff76f554f83b43f4f3cc55d6b59eb0f0f/src/progpy/data_models/dmd.py
