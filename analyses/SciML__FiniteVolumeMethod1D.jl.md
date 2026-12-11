# SciML/FiniteVolumeMethod1D.jl

## 개요
1D 반응-확산 FVM → ODEProblem. relevance: partial(작지만 JIT 사전컴파일·희소 패턴 예시).

## 기법
1. **3중대각 패턴 사전 할당** (`src/equations.jl::jacobian_sparsity`, nnz=3(n-2)+4) → `jac_prototype`.
2. **PrecompileTools 워크로드** (`src/precompilation.jl`): 대표 생성자·문제를 미리 컴파일해 첫 호출 지연 감소.
3. **in-place + @inbounds 우변** (`pde_odes!`).
4. Dirichlet 경계는 DiscreteCallback 으로 매 스텝 덮어쓰기.

## 반면교사
- 노드 루프라 D 를 노드당 3회 평가(면 기준이면 1회, 추정).
- `update_rhs!`가 `rhs(u[begin], t)` 사용 — `u[end]` 여야 할 것으로 보임(추정).

## 검증
heat/porous_medium/robin/fisher 테스트, AirspeedVelocity PR 벤치.

## 출처
- https://github.com/SciML/FiniteVolumeMethod1D.jl/blob/a6e46229a6f9263e4bb2fe26836c2d5106d45ec3/src/equations.jl
- https://github.com/SciML/FiniteVolumeMethod1D.jl/blob/a6e46229a6f9263e4bb2fe26836c2d5106d45ec3/src/solve.jl
- https://github.com/SciML/FiniteVolumeMethod1D.jl/blob/a6e46229a6f9263e4bb2fe26836c2d5106d45ec3/src/precompilation.jl
