# 노드·엣지 국소 물리 함수를 순방향 AD(작은 Dual)로 미분해 전역 희소 Jacobian에 덧셈 조립 (`local-ad-sparse-assembly`)

- 분류: `differentiation`
- 병목: `algorithmic-complexity`, `developer-time`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [WIAS-PDELib/VoronoiFVM.jl](../../analyses/WIAS-PDELib__VoronoiFVM.jl.md)

- 근거: [src/vfvm_assembly.jl · ResJacEvaluator (rea_evaluator, stor_evaluator), asm_jac / _addnz](https://github.com/WIAS-PDELib/VoronoiFVM.jl/blob/0e89c506fe5e16a9313599b26735a85ffc9e140e/src/vfvm_assembly.jl), [src/vfvm_system.jl · AutoSparse(AutoForwardDiff(); sparsity_detector = ..., coloring_algorithm = GreedyColoringAlgorithm())](https://github.com/WIAS-PDELib/VoronoiFVM.jl/blob/0e89c506fe5e16a9313599b26735a85ffc9e140e/src/vfvm_system.jl)
- 학습에 쓰는 법: 미분 가능한 시뮬레이터에서 전역 AD 대신 국소 커널 단위 순방향 AD + 희소 조립으로 Jacobian 비용을 국소 크기에 묶는다.
- 함정: 전역 generic operator 는 희소성 탐지(Tracer 또는 사용자 제공) + 그리디 색칠이 필요.

