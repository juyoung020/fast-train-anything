# 다중 종료 조건(tolfun·tolx·정체·조건수·발산·timeout) (`layered-termination-criteria`)

- 분류: `convergence-control`
- 병목: `iteration-count`, `wallclock-eval-cost`
- 사용 저장소: 2개

다른 이름: 경사·목적·스텝 크기 수렴 + persistence(연속 충족 횟수) + 같은 점에 겹친 궤적 종료 / 다중 종료 조건(tolfun·tolx·정체·조건수·발산·timeout)

## 사례

### [CMA-ES/pycma](../../analyses/CMA-ES__pycma.md)

- 근거: [cma/options_parameters.py · tolfun, tolfunhist, tolx, tolstagnation, tolxstagnation, tolconditioncov, tolfacupx, timeout](https://github.com/CMA-ES/pycma/blob/55da5265bf4ebb381a686619aa2cc58d65f08c52/cma/options_parameters.py), [cma/evolution_strategy.py · _CMAStopDict.__call__](https://github.com/CMA-ES/pycma/blob/55da5265bf4ebb381a686619aa2cc58d65f08c52/cma/evolution_strategy.py)
- 학습에 쓰는 법: 탐색 예산을 낭비하지 않도록 함수값 정체·스텝 크기 붕괴·조건수 폭발을 각각 감지해 조기 종료하고 재시작에 넘긴다.
- 함정: noise 가 있으면 tolfun/tolfunhist 기본값이 너무 일찍 멈출 수 있어 코드가 0 으로 바꾸는 분기가 있다

### [idaholab/raven](../../analyses/idaholab__raven.md)

- 근거: [ravenframework/Optimizers/GradientDescent.py · GradientDescent._requiredPersistence / _terminateFollowers](https://github.com/idaholab/raven/blob/804e722fac09b51c475a70884aad38560f40675f/ravenframework/Optimizers/GradientDescent.py)
- 학습에 쓰는 법: 여러 시작점 병렬 탐색에서 다른 궤적을 따라가는 중복 궤적을 끊어 평가를 아낀다.
- 함정: persistence 없이 한 번 충족으로 끝내면 잡음 때문에 거짓 수렴

