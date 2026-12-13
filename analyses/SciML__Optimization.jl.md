# SciML/Optimization.jl analysis

## Overview
Julia's unified optimization frontend. With one `OptimizationFunction(f, adtype)` + `OptimizationProblem`, dozens of local, global, gradient-based, gradient-free and constrained solvers (subpackages under lib/) can be swapped. From the speed viewpoint the key is not the solvers but the **common layer (OptimizationBase)**: AD preparation, sparse differentiation, caching and compilation management. relevance: core.

## Speed claims
| Claim | Source |
|---|---|
| No published numbers (only per-PR benchmark comparisons) | .github/workflows/benchmark.yml |

## Techniques
### AD preparation reuse (ad-preparation-reuse)
- `OptimizationDIExt.jl`/`OptimizationDISparseExt.jl` `instantiate_function`: DifferentiationInterface's `prepare_gradient/hessian/jacobian/hvp` is built once at problem creation → the closure `grad(res, θ)` reuses `gradient!(..., prep_grad, ...)`.
- Pitfalls: if the input type changes, `_prep_valid` fails → path without preparation.

### Sparse AD + coloring (jacobian-coloring)
- Pattern detected with `TracerSparsityDetector`, coloring with `GreedyColoringAlgorithm`. Comment: "sparsity detection + coloring is the expensive part ... built once and shared".

### Cache reinitialization (solver-cache-reinit)
- `init` → `solve!` → `reinit!(cache; u0, p, lb, ub, lcons, ucons)`. For parameter sweeps and warm starts.

### Type erasure (type-erasure-despecialize)
- `DespecializedFunction{K}`: f is hidden in the `Any` field so that all objective functions have the same cache type → no recompilation, at the cost of one dynamic dispatch per call.

### Precompilation (precompile-workload)
- `precompilation.jl` `@compile_workload` precompile the Rosenbrock problem construction path.

### Reactant compilation (compiled-objective-reactant)
- `CompiledCall`: thunk cache of `Reactant.compile` per argument type signature. The documentation says host arrays are copied every time, so place device arrays beforehand.

### Adam→BFGS (adam-then-bfgs-polyalgorithm)
- `PolyOpt`: if the loss is deterministic and unbounded, Adam (0.01) 300 iterations → `remake(u0=res1.u)` → BFGS (initial_stepnorm=0.01).

## Verification and measurement
- AirspeedVelocity.jl benchmark per PR (julia 1, lts) → job summary. Setup time and solve time are separated.

## Anti-patterns
- If only a first-order ADtype is given to a second-order solver, the automatic SecondOrder combination warns it is "suboptimal" → an explicit SecondOrder is recommended.

## Sources
- https://github.com/SciML/Optimization.jl/blob/cd8bddaba55893b48c13eef799ff6ae89c23fc61/lib/OptimizationBase/src/OptimizationDISparseExt.jl
- https://github.com/SciML/Optimization.jl/blob/cd8bddaba55893b48c13eef799ff6ae89c23fc61/lib/OptimizationBase/src/despecialize.jl
- https://github.com/SciML/Optimization.jl/blob/cd8bddaba55893b48c13eef799ff6ae89c23fc61/lib/OptimizationBase/src/cache.jl
- https://github.com/SciML/Optimization.jl/blob/cd8bddaba55893b48c13eef799ff6ae89c23fc61/lib/OptimizationReactant/src/OptimizationReactant.jl
- https://github.com/SciML/Optimization.jl/blob/cd8bddaba55893b48c13eef799ff6ae89c23fc61/lib/OptimizationPolyalgorithms/src/OptimizationPolyalgorithms.jl
- https://github.com/SciML/Optimization.jl/blob/cd8bddaba55893b48c13eef799ff6ae89c23fc61/benchmark/benchmarks.jl
