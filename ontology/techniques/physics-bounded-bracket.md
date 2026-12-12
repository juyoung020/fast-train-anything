# 작동점 RPM 브래킷을 물리로 제한(최대 전진비→rpm_min (`physics-bounded-bracket`)

- 분류: `convergence-control`
- 병목: `correctness-risk`, `iteration-count`
- 사용 저장소: 1개

다른 이름: 작동점 RPM 브래킷을 물리로 제한(최대 전진비→rpm_min, KV×전압×스로틀→rpm_max), 무한값이면 최저 유효 RPM 탐색, 브래킷 실패는 infeasible 결과로

## 사례

### [Setuav/PyThrust](../../analyses/Setuav__PyThrust.md)

- 근거: [pythrust/propulsion/solver.py · PropulsionSolver.solve_operating_point / _lowest_valid_rpm](https://github.com/Setuav/PyThrust/blob/2cf072e0457d9824e4ba0797fa828ce1e2243ae0/pythrust/propulsion/solver.py)
- 학습에 쓰는 법: 트림·평형 계산은 물리 한계로 브래킷을 잡아 brentq 가 항상 수렴하게.

