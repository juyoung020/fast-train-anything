# OpenSourceAWE/VortexStepMethod.jl

- Commit `07c49672`, Julia, MIT, 21 stars. Vortex Step Method for kite (AWE) wings.
- relevance: core: fixed-size solves with nearly zero allocation + an allocation-count CI gate.

## Speed claims
| Claim | Source | Condition |
|---|---|---|
| Python 32.0 ms → Julia 0.45 ms (≈71x) | comment in `test/bench_solve.jl` | Ryzen 7950X, 20 panels, solve_base! |
| Julia 0.35 ms | comment in `examples/bench.jl` | single @time |

## Techniques
### 1. Allocation budget test (`allocation-budget-test`)
```julia
result = @benchmark gamma_loop!(...) samples=1 evals=1
@test result.allocs ≤ 10
result = @benchmark solve_base!($solver, $body_aero, nothing) samples=1 evals=1
@test result.allocs <= 55
```

### 2. Statically sized buffers (`static-size-preallocated-buffers`)
- `Solver{P,U,T}`: panel count P in the type, `MVector{P,T}`, `LazyBufferCache` (dual-number accommodation).

### 3. Convergence control (`relaxed-fixed-point-retry`, `inplace-newton-fd-jacobian`, `elliptic-initial-guess`)
- LOOP: relaxation 0.03, rtol 1e-5, up to 1500 iterations, on failure retry with half the relaxation.
- NONLIN: FD Jacobian by perturbing column by column → `LAPACK.getrf!/getrs!` → halving backtracking up to 7 times.
- Elliptic-distribution initial value or pass the previous solution.

### 4. Linearization (`dual-shadow-linearize`), precompilation (`precompile-workload`)
- `make_dual_shadow` caches objects duplicated for the dual-number type, DifferentiationInterface backend.

## Verification
- Allocation-cap test, Aqua. Comparison with analytic solutions is separate in the test folder (examples such as the elliptic wing).

## Anti-patterns
- Python comparison numbers exist only in comments.

## Use in training
- Pin the allocations and recompilation count of the environment step with tests; the internal nonlinear solve uses Newton if small and a conservative retry on failure.

## Sources
- https://github.com/OpenSourceAWE/VortexStepMethod.jl/blob/07c49672b5aac6a45081fd52daae239080a23df3/src/solver.jl
- https://github.com/OpenSourceAWE/VortexStepMethod.jl/blob/07c49672b5aac6a45081fd52daae239080a23df3/test/bench.jl
- https://github.com/OpenSourceAWE/VortexStepMethod.jl/blob/07c49672b5aac6a45081fd52daae239080a23df3/test/bench_solve.jl
- https://github.com/OpenSourceAWE/VortexStepMethod.jl/blob/07c49672b5aac6a45081fd52daae239080a23df3/examples/bench.jl
- https://github.com/OpenSourceAWE/VortexStepMethod.jl/blob/07c49672b5aac6a45081fd52daae239080a23df3/src/precompile.jl
