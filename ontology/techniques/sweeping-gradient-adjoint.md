# 이벤트 있는 ODE 의 스위핑 기울기법(역방향 adjoint 를 순방향 해 보간으로) (`sweeping-gradient-adjoint`)

- 분류: `differentiation`
- 병목: `memory-capacity`, `wallclock-eval-cost`
- 사용 저장소: 1개

## 사례

### [nasa/condor](../../analyses/nasa__condor.md)

- 근거: [src/condor/solvers/sweeping_gradient_method.py · ResultInterpolant / AdjointResult](https://github.com/nasa/condor/blob/272b8d5c86e49f8fa5682433fca2d3ea6a3b3808/src/condor/solvers/sweeping_gradient_method.py), [src/condor/implementations/sgm_trajectory.py · sgm_trajectory](https://github.com/nasa/condor/blob/272b8d5c86e49f8fa5682433fca2d3ea6a3b3808/src/condor/implementations/sgm_trajectory.py)
- 학습에 쓰는 법: 궤적 최적화·미분 가능 시뮬에서 이벤트(단계 전환)가 있어도 adjoint 기울기를 얻는 방법.
- 함정: 순방향 해를 구간별 스플라인으로 보관해 역방향 적분 때 평가 — 보간 오차가 기울기 오차로

