# SciML/FiniteVolumeMethod.jl

## 개요
DelaunayTriangulation 메시 위 정점 중심 FVM → ODE(method of lines) → DifferentialEquations.jl. relevance: partial(PDE 기반 환경의 CPU 병렬·희소 Jacobian 요령).

## 속도 주장
없음. PR 마다 AirspeedVelocity 벤치(`.github/workflows/benchmark.yml`).

## 기법
1. **스레드별 du 복제 누적** (`src/equations/main_equations.jl::parallel_fvm_eqs!`, `src/solve.jl::get_multithreading_parameters`): 삼각형·경계모서리를 스레드 수로 청크, 각 스레드가 자기 열에 누적 → 합산. DiffCache 로 Dual 수 대응.
2. **메시 기반 Jacobian 희소 패턴** (`jacobian_sparsity`): 평균 이웃 6 으로 sizehint, 연립계는 N×N 블록.
3. **선형 템플릿** (`specific_problems/diffusion_equation.jl`): du/dt=Au+b 를 미리 조립, u 에 1 을 붙여 b 흡수 → `MatrixOperator`.
4. **Val 로 직렬/병렬 고정**, 5. **기하 사전계산**(`TriangleProperties` NTuple{9}).

## 반면교사
- 선형 템플릿이 `zeros(n+1,n+1)` 밀집 배열로 조립 후 `sparse` → 메모리 O(n²). 큰 메시에선 COO 로 바로 조립해야 함.

## 출처
- https://github.com/SciML/FiniteVolumeMethod.jl/blob/c763fd3f7d1ada547265ed1484e128c2537cd6de/src/equations/main_equations.jl
- https://github.com/SciML/FiniteVolumeMethod.jl/blob/c763fd3f7d1ada547265ed1484e128c2537cd6de/src/solve.jl
- https://github.com/SciML/FiniteVolumeMethod.jl/blob/c763fd3f7d1ada547265ed1484e128c2537cd6de/src/specific_problems/diffusion_equation.jl
- https://github.com/SciML/FiniteVolumeMethod.jl/blob/c763fd3f7d1ada547265ed1484e128c2537cd6de/.github/workflows/benchmark.yml
