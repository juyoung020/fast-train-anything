# SciML/NonlinearSolve.jl 분석

- 저장소: https://github.com/SciML/NonlinearSolve.jl
- 분석 커밋: `af09fe98e09c526e259b0dbae7bc321163f65b2d`
- 관련도: `core`
- 분야: `math-optimization`, `ode-dae`, `linear-algebra-lib`, `gpu-programming`

## 요약

Julia SciML 생태계의 핵심 비선형 방정식·최소제곱 풀이기 모노레포이다. 단일 대규모 희소/행렬없는 시스템부터 수만 개 파라미터를 병렬로 푸는 소형 GPU 커널 내장 풀이까지 전 스펙트럼에 걸쳐 메모리 할당 제거, 야코비안/분해 재사용, JIT 재컴파일 억제, 자동 알고리즘 에스컬레이션 기법을 체계적으로 구현하고 있다.

## 핵심 성능 기법

### 1. 적응형 야코비안·LU 분해 재사용 (`adaptive-jacobian-reuse`)
- 근거: [`lib/NonlinearSolveFirstOrder/src/jacobian_reuse.jl`](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveFirstOrder/src/jacobian_reuse.jl) (`JacobianReuse`, `JACOBIAN_REUSE_SIZE_CUTOFF`)
- 수정 뉴턴(modified Newton) 정책을 구체 타입으로 표현해 런타임 차원 비교(`length(u) >= 16`)를 타입 안정하게 유지한다. 잔차 감소율(`max_residual_ratio = 0.1`)과 재사용 횟수(`max_age = 10`)를 감시하며, 내부 상태가 변하는 `StatefulJacobianOperator`에서는 자동 비활성화한다.

### 2. Eisenstat-Walker 비정확 Newton-Krylov (`eisenstat-walker-inexact-newton`) & 행렬 없는 풀이 (`matrix-free-newton-krylov`)
- 근거: [`lib/NonlinearSolveFirstOrder/src/eisenstat_walker.jl`](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveFirstOrder/src/eisenstat_walker.jl) (`EisenstatWalkerForcing2`), [`lib/NonlinearSolveBase/src/jacobian.jl`](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveBase/src/jacobian.jl) (`construct_jacobian_cache`)
- 반복 선형풀이기가 구체 행렬 `A`를 요구하지 않으면 `JacobianOperator`(JVP/VJP 기반)로 행렬 생성을 건너뛰고, 비선형 잔차 비율에 따라 선형 허용오차 η_k를 조절해 초기 반복의 과풀이(over-solving)를 막는다.

### 3. 희소 야코비안 그래프 컬러링 (`sparse-jacobian-coloring`)
- 근거: [`lib/NonlinearSolveBase/ext/NonlinearSolveBaseSparseMatrixColoringsExt.jl`](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveBase/ext/NonlinearSolveBaseSparseMatrixColoringsExt.jl) (`select_fastest_coloring_algorithm`)
- 사용자 `colorvec`이 있으면 `ConstantColoringAlgorithm`, 없으면 `GreedyColoringAlgorithm(LargestFirst())`를 선택해 `DifferentiationInterface.prepare_jacobian`과 결합하여 야코비안 평가 비용을 O(N)에서 색채 수 O(χ)로 줄인다.

### 4. 소유 복사본 별칭 인플레이스 LU 재분해 (`owned-alias-inplace-lu-refactor`)
- 근거: [`lib/NonlinearSolveBase/src/linear_solve.jl`](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveBase/src/linear_solve.jl) (`construct_linear_solver`, `alias_A_for_refactorization`), [`lib/NonlinearSolveBase/src/jacobian.jl`](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveBase/src/jacobian.jl) (`FixedShapeJacobianDestination`)
- 초기화 시점에만 `copy(A)`로 자체 버퍼를 한 번 만들고 `alias_A = true`로 `LinearSolve`에 넘겨, 이후 재분해마다 `copyto!` 후 인플레이스 `lu!`를 수행한다. 호출자의 야코비안 버퍼 `J`(신뢰영역·선탐색이 사후 참조)를 보존하면서도 매 반복 O(n^2) 힙 복사를 제거한다.

### 5. 정적 튜플 폴리아고리즘 사다리 및 승자 유지 (`polyalgorithm-warm-retain`)
- 근거: [`lib/NonlinearSolveBase/src/polyalg.jl`](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveBase/src/polyalg.jl) (`NonlinearSolvePolyAlgorithm`), [`src/poly_algs.jl`](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/src/poly_algs.jl) (`FastShortcutNonlinearPolyalg`), [`src/default.jl`](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/src/default.jl)
- `u0_len <= 25`이면 `NewtonRaphson`부터, 그 이상이면 준뉴턴(`Broyden`/`Klement`)부터 시도해 실패 시 `TrustRegion`/`LevenbergMarquardt`로 승격한다. 서브캐시는 지연 생성하며 `retain_best = true`로 직전 성공 알고리즘을 기억하되 8회마다 재탐색한다.

### 6. `FunctionWrappers` 자동 비특수화 (`function-wrapper-despecialize`)
- 근거: [`lib/NonlinearSolveBase/src/autospecialize.jl`](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveBase/src/autospecialize.jl) (`AutoSpecializeCallable`, `ParameterDespecializationWrapper`)
- 함수·파라미터 타입을 지워 재컴파일을 막고, Enzyme AD나 AD 기반 희소성 탐지 시에는 `get_raw_f`로 래퍼를 벗겨 호환성을 유지한다.

### 7. `StaticArrays` + `KernelAbstractions` GPU 단일 커널 파라미터 스윕 (`static-array-gpu-kernel-solve`)
- 근거: [`lib/SimpleNonlinearSolve/src/SimpleNonlinearSolve.jl`](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/SimpleNonlinearSolve/src/SimpleNonlinearSolve.jl), [`docs/src/tutorials/nonlinear_solve_gpus.md`](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/docs/src/tutorials/nonlinear_solve_gpus.md) (`parallel_nonlinearsolve_kernel!`)
- 200방정식 이하의 소형 시스템을 다수 파라미터에 대해 풀 때, GPUArray 연산별 커널 연쇄 대신 무할당 `SimpleNonlinearSolve` + `StaticArrays` + `ImmutableNonlinearProblem`을 단일 `@kernel`로 컴파일해 커널 런치 오버헤드를 제거한다.

## 검증 및 할당 회귀 게이트

- [`lib/NonlinearSolveBase/test/allocation_fastpaths.jl`](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveBase/test/allocation_fastpaths.jl): 밀집 야코비안 캐시 평가, `FixedShapeJacobianDestination`의 `reshape`, 동일 버퍼 `restructure`가 모두 `0` 바이트 할당임을 단언.
- [`lib/NonlinearSolveBase/test/lu_refactorization_allocs.jl`](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveBase/test/lu_refactorization_allocs.jl): n=50 밀집 행렬 재분해 시 할당량이 `sizeof(A) ÷ 2` 미만이며 원본 `A`가 변형되지 않음을 테스트.
