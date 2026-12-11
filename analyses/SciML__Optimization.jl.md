# SciML/Optimization.jl 분석

## 개요
Julia의 통합 최적화 프런트엔드. `OptimizationFunction(f, adtype)` + `OptimizationProblem` 하나로 국소·전역·기울기·무기울기·제약 솔버 수십 개(lib/ 하위 서브패키지)를 바꿔 끼운다. 속도 관점 핵심은 솔버가 아니라 **공통 계층(OptimizationBase)** 의 AD 준비·희소 미분·캐시·컴파일 관리. relevance: core.

## 속도 주장
| 주장 | 출처 |
|---|---|
| 수치 발표 없음 (PR별 벤치 비교만) | .github/workflows/benchmark.yml |

## 기법
### AD 준비물 재사용 (ad-preparation-reuse)
- `OptimizationDIExt.jl`/`OptimizationDISparseExt.jl` `instantiate_function`: DifferentiationInterface의 `prepare_gradient/hessian/jacobian/hvp`를 문제 생성 시 한 번 → 클로저 `grad(res, θ)`가 `gradient!(..., prep_grad, ...)` 재사용.
- 함정: 입력 타입이 바뀌면 `_prep_valid` 실패 → 준비 없는 경로.

### 희소 AD + 색칠 (sparse-ad-coloring)
- `TracerSparsityDetector`로 패턴 검출, `GreedyColoringAlgorithm`으로 색칠. 주석: "sparsity detection + coloring is the expensive part ... built once and shared".

### 캐시 재초기화 (solver-cache-reinit)
- `init` → `solve!` → `reinit!(cache; u0, p, lb, ub, lcons, ucons)`. 파라미터 스윕·웜스타트용.

### 타입 소거 (type-erasure-despecialize)
- `DespecializedFunction{K}`: f를 `Any` 필드에 숨겨 모든 목적함수가 같은 캐시 타입 → 재컴파일 없음, 대가는 호출당 동적 디스패치 1회.

### 사전 컴파일 (precompile-workload)
- `precompilation.jl` `@compile_workload`로 Rosenbrock 문제 생성 경로 사전 컴파일.

### Reactant 컴파일 (compiled-objective-reactant)
- `CompiledCall`: 인자 타입 서명별 `Reactant.compile` thunk 캐시. 호스트 배열이면 매번 복사되니 장치 배열을 미리 두라고 문서화.

### Adam→BFGS (adam-then-bfgs-polyalgorithm)
- `PolyOpt`: 손실 결정적이고 경계 없으면 Adam(0.01) 300회 → `remake(u0=res1.u)` → BFGS(initial_stepnorm=0.01).

## 검증·측정
- PR마다 AirspeedVelocity.jl 벤치(julia 1, lts) → 잡 요약. 구성 시간과 풀이 시간 분리.

## 반면교사
- 2차 솔버에 1차 ADtype만 주면 자동 SecondOrder 조합이 "suboptimal"이라고 경고 → 명시적 SecondOrder 권장.

## 출처
- https://github.com/SciML/Optimization.jl/blob/cd8bddaba55893b48c13eef799ff6ae89c23fc61/lib/OptimizationBase/src/OptimizationDISparseExt.jl
- https://github.com/SciML/Optimization.jl/blob/cd8bddaba55893b48c13eef799ff6ae89c23fc61/lib/OptimizationBase/src/despecialize.jl
- https://github.com/SciML/Optimization.jl/blob/cd8bddaba55893b48c13eef799ff6ae89c23fc61/lib/OptimizationBase/src/cache.jl
- https://github.com/SciML/Optimization.jl/blob/cd8bddaba55893b48c13eef799ff6ae89c23fc61/lib/OptimizationReactant/src/OptimizationReactant.jl
- https://github.com/SciML/Optimization.jl/blob/cd8bddaba55893b48c13eef799ff6ae89c23fc61/lib/OptimizationPolyalgorithms/src/OptimizationPolyalgorithms.jl
- https://github.com/SciML/Optimization.jl/blob/cd8bddaba55893b48c13eef799ff6ae89c23fc61/benchmark/benchmarks.jl
