# OpenSourceAWE/VortexStepMethod.jl

- 커밋 `07c49672`, Julia, MIT, 별 21. 연(AWE) 날개 Vortex Step Method.
- relevance: core — 할당 0에 가까운 고정 크기 풀이 + 할당 수 CI 게이트.

## 속도 주장
| 주장 | 출처 | 조건 |
|---|---|---|
| Python 32.0 ms → Julia 0.45 ms (≈71배) | `test/bench_solve.jl` 주석 | Ryzen 7950X, 20 패널, solve_base! |
| Julia 0.35 ms | `examples/bench.jl` 주석 | @time 단발 |

## 기법
### 1. 할당 예산 테스트 (`allocation-budget-test`)
```julia
result = @benchmark gamma_loop!(...) samples=1 evals=1
@test result.allocs ≤ 10
result = @benchmark solve_base!($solver, $body_aero, nothing) samples=1 evals=1
@test result.allocs <= 55
```

### 2. 정적 크기 버퍼 (`static-size-preallocated-buffers`)
- `Solver{P,U,T}`: 패널 수 P를 타입에, `MVector{P,T}`, `LazyBufferCache`(이중수용).

### 3. 수렴 제어 (`relaxed-fixed-point-retry`, `inplace-newton-fd-jacobian`, `elliptic-initial-guess`)
- LOOP: 완화 0.03, rtol 1e-5, 최대 1500회, 실패 시 완화 절반 재시도.
- NONLIN: 열마다 섭동해 FD 야코비안 → `LAPACK.getrf!/getrs!` → 반감 7회 백트래킹.
- 타원 분포 초기값 또는 직전 해 전달.

### 4. 선형화 (`dual-shadow-linearize`), 사전 컴파일 (`precompile-workload`)
- `make_dual_shadow`로 이중수 타입 복제 객체 캐시, DifferentiationInterface 백엔드.

## 검증
- 할당 상한 테스트, Aqua. 해석해 대조는 테스트 폴더 내 별도(타원익 등 예제).

## 반면교사
- 파이썬 비교 수치가 주석뿐.

## 학습에 쓰는 법
- 환경 step 의 할당·재컴파일 수를 테스트로 고정, 내부 비선형 풀이는 작으면 뉴턴, 실패 시 보수적 재시도.

## 출처
- https://github.com/OpenSourceAWE/VortexStepMethod.jl/blob/07c49672b5aac6a45081fd52daae239080a23df3/src/solver.jl
- https://github.com/OpenSourceAWE/VortexStepMethod.jl/blob/07c49672b5aac6a45081fd52daae239080a23df3/test/bench.jl
- https://github.com/OpenSourceAWE/VortexStepMethod.jl/blob/07c49672b5aac6a45081fd52daae239080a23df3/test/bench_solve.jl
- https://github.com/OpenSourceAWE/VortexStepMethod.jl/blob/07c49672b5aac6a45081fd52daae239080a23df3/examples/bench.jl
- https://github.com/OpenSourceAWE/VortexStepMethod.jl/blob/07c49672b5aac6a45081fd52daae239080a23df3/src/precompile.jl
