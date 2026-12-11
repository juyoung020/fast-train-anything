# SAP 접촉 문제를 볼록 뉴턴 + 정확/백트래킹 선탐색으로, 초기 추정이 이미 수렴이면 분해 생략 (`sap-newton-exact-line-search`)

- 분류: `contact-collision`
- 병목: `compute-bound`, `iteration-count`
- 사용 저장소: 1개

## 사례

### [RobotLocomotion/drake](../../analyses/RobotLocomotion__drake.md)

- 근거: [multibody/contact_solvers/sap/sap_solver.cc · SapSolver::SolveWithGuess (momentum_residual <= abs_tol + rel_tol*momentum_scale, LineSearchType kBackTracking/kExact)](https://github.com/RobotLocomotion/drake/blob/b7e435642eec13fdfa17b15b1c892ede74df4c6b/multibody/contact_solvers/sap/sap_solver.cc), [multibody/contact_solvers/sap/sap_solver.cc · DoNewtonWithBisectionFallback](https://github.com/RobotLocomotion/drake/blob/b7e435642eec13fdfa17b15b1c892ede74df4c6b/multibody/contact_solvers/sap/sap_solver.cc)
- 학습에 쓰는 법: 강체 접촉을 볼록 최적화로 바꿔 무조건 수렴하는 뉴턴을 쓰면 접촉 많은 장면의 스텝 시간이 안정됨. 직전 스텝 해를 초기값으로 넣으면 대부분 1~2회 반복.
- 함정: 정확 선탐색은 1차원 뉴턴이 실패하면 이분법으로 떨어짐 — 반복 수 상한 관리 필요
- 함정: 비용 기준과 모멘텀 잔차 기준 두 개를 함께 써야 조기 종료가 안전

