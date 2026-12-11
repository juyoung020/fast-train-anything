# AutoDiff 입력은 double 로 풀고 음함수 정리로 기울기 — 헤시안 분해 재사용 (`implicit-diff-reuse-factorization`)

- 분류: `differentiation`
- 병목: `algorithmic-complexity`, `compute-bound`
- 사용 저장소: 1개

## 사례

### [RobotLocomotion/drake](../../analyses/RobotLocomotion__drake.md)

- 근거: [multibody/contact_solvers/sap/sap_solver.cc · SapSolver<AutoDiffXd>::SolveWithGuess (H·∂v/∂θ = −∂m/∂θ, EvalHessianFactorizationCache ... SolveInPlace)](https://github.com/RobotLocomotion/drake/blob/b7e435642eec13fdfa17b15b1c892ede74df4c6b/multibody/contact_solvers/sap/sap_solver.cc)
- 학습에 쓰는 법: 미분 가능 시뮬에서 반복 솔버를 AD 로 펼치지 말고, 수렴해에서 이미 분해한 행렬로 선형계 한 번 더 풀어 기울기를 얻는다(반복 횟수와 무관한 비용).
- 함정: 해가 수렴했다는 가정 위의 기울기 — 미수렴 시 기울기도 틀림

