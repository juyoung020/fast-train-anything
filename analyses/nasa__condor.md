# nasa/condor 분석

- 커밋 272b8d5c86e49f8fa5682433fca2d3ea6a3b3808 / 별 64 / 파이썬 / relevance: partial

## 개요
"엔지니어를 위한" 수학 모델링 프레임워크(NASA Ames, JOSS 2025). `AlgebraicSystem`·`OptimizationProblem`·`TrajectoryAnalysis` 를 수식처럼 선언하면 CasADi 심볼 백엔드가 IPOPT/SLSQP·rootfinder·SUNDIALS 에 연결한다. 항공기 합성·궤도 설계에 쓰였다.

## 속도 주장
없음.

## 기법
1. **반복 풀이 웜스타트** (`solvers/casadi_warmstart_wrapper.py`): `last_x` 를 변수별 플래그로 초기값에 덮어씀. nlpsol·rootfinder 공통.
2. **해 위치 민감도 콜백**: 안쪽 풀이를 casadi.Callback 으로 만들고 `placeholder_jacobian`(·헤시안)을 마지막 해에서 평가해 바깥 AD 에 제공.
3. **이벤트 영점 국소화** (`sweeping_gradient_method.py` `find_root`): 최근 최대 4점으로 스플라인(차수 ≤3)을 만들어 이벤트 함수와 상태를 보간, brentq. `reset_step_after_event` 로 이벤트 뒤 첫 스텝 크기 초기화.
4. **스위핑 기울기법(SGM)**: 순방향 해를 구간 스플라인(`ResultInterpolant`)으로 저장해 이벤트를 넘나드는 adjoint 를 역방향 적분.

## 반면교사
- 민감도 콜백이 `last_p != run_p` 일 때 해가 아닌 추정 초기값에서 야코비안을 계산(주석에 미해결로 표시).

## 학습에 쓰는 법
중첩(바깥 학습/안쪽 풀이) 구조에서 웜스타트 + 마지막 해 민감도 재사용, 이벤트 시각은 보간으로.

## 출처
- https://github.com/nasa/condor/blob/272b8d5c86e49f8fa5682433fca2d3ea6a3b3808/src/condor/solvers/casadi_warmstart_wrapper.py
- https://github.com/nasa/condor/blob/272b8d5c86e49f8fa5682433fca2d3ea6a3b3808/src/condor/solvers/sweeping_gradient_method.py
- https://github.com/nasa/condor/blob/272b8d5c86e49f8fa5682433fca2d3ea6a3b3808/paper/paper.md
