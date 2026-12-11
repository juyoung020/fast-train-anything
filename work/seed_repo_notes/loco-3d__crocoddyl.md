# loco-3d/crocoddyl

- 분야: 접촉 있는 로봇 최적제어 FDDP / C++

## 속도 주장
- README에 수치 없음. 벤치 `benchmarks-cpp-quadrupedal_gaits`

## 속도를 낸 방법
- Pinocchio 해석적 미분
- **노드별 미분 계산 병렬** (`include/crocoddyl/core/optctrl/shooting.hxx::calcDiff`):
  ```cpp
  parallelFor(0, T_, nthreads_, [&](const std::size_t i) {
    running_models_[i]->calcDiff(running_datas_[i], xs[i], us[i]); });
  ```
- 미분 코드 생성 CppADCodeGen (`include/crocoddyl/core/codegen/action.hpp`)
- GPU로 옮기면 노드 × env 2차원 그리드 (추정)
