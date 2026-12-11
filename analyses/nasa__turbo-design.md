# nasa/turbo-design 분석

- 커밋 4be23d16d82d7d7264821f038937ba233cac7204 / 별 115 / 파이썬(+노트북) / relevance: partial

## 개요
반경 평형 방정식으로 축류 터빈·압축기 열(row)별 유선을 풀고, 손실 상관식(Ainley-Mathieson, Kacker-Okapuu, Craig-Cox, Traupel, Lieblein 등)을 CSV 보간(`LossInterp`)해 효율을 구한다. 원심 압축기 솔버도 별도. 학습 고속화와 직접 관련은 적지만 반복 풀이의 수렴 판정·완화와 RHS 안 객체 생성 반면교사가 있다.

## 속도 주장
없음.

## 기법
1. **브래킷 근 뒤 물리 잔차 재확인** (`centrifugal/solver.py` `_solve_coupled_meridional_velocity`): brentq 의 xtol 은 Cm 구간 폭일 뿐이라며, 반환 근에서 질량유량 상대 잔차를 다시 계산해 `residual_tol`(1e-8) 초과 시 `NotConverged` 예외.
2. **완화된 외부 반복** (`turbine_spool.py` `solve_massflow_for_power`): relax 0.7, 상하한 클리핑, 상대 허용오차 1e-3, 최대 8회.
3. **유선 웜스타트** (`solve_radeq.py` `adjust_streamlines`): 질량유량 분율로 유선 위치를 재배치해 다음 반복에 사용.
4. 압축기 목표 압력비는 `minimize_scalar(method="bounded")` 1차원 탐색.

## 반면교사
```python
def ode_radeq_streamtube(r, y):
    phi = interp1d(row_radius, row.phi)(r)
    alpha = interp1d(row_radius, row.alpha2)(r)
    ...
    dVm_dr = float(interp1d(row_radius, np.gradient(row.Vm, row_radius))(r))
```
RHS 호출마다 보간기·기울기 재생성. 보간기를 한 번 만들어 클로저로 넘기면 된다.

## 학습에 쓰는 법
환경 안 반복 풀이는 (a) 잔차 기반 수렴 판정 (b) 완화+클리핑 (c) 이전 해 웜스타트 세 가지를 기본으로.

## 출처
- https://github.com/nasa/turbo-design/blob/4be23d16d82d7d7264821f038937ba233cac7204/turbodesign/centrifugal/solver.py
- https://github.com/nasa/turbo-design/blob/4be23d16d82d7d7264821f038937ba233cac7204/turbodesign/turbine_spool.py
- https://github.com/nasa/turbo-design/blob/4be23d16d82d7d7264821f038937ba233cac7204/turbodesign/radeq.py
- https://github.com/nasa/turbo-design/blob/4be23d16d82d7d7264821f038937ba233cac7204/turbodesign/solve_radeq.py
