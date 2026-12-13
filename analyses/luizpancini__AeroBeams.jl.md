# luizpancini/AeroBeams.jl

commit `285efa818b70a610ab5d2fcfbece14340ec4bb72` · MIT · Julia · relevance: partial

## Overview
A Julia package that solves aeroelasticity (static, dynamic, trim, eigenvalue, flutter) with geometrically exact beam finite elements + dynamic-stall (improved Beddoes-Leishman) aerodynamics. The core is how `src/SystemSolver.jl` runs the nonlinear solve.

## Speed claims
None.

## Techniques
1. **Precomputed sparsity pattern (sparsity-pattern-precompute, new technique)**: `src/Problem.jl` `initialize_jacobian_sparsity_pattern`.
2. **LU with reused symbolic analysis (lu-symbolic-reuse, new technique)**: `lu!(luCache, J; reuse_symbolic=true)` in `factorize_jacobian!`, and `lu(J)` on failure (structure change).
3. **Skipping Jacobian updates (jacobian-reuse-heuristic, new technique)**: in `convRate = ϵ_prev/ϵ` and `:NewtonChord`, the structural and aerodynamic Jacobians are each skipped by thresholds.
4. **Load continuation + step halving (load-continuation-step-halving, new technique)**: on failure `σStep/2`, restore the previous state, and stop at the minimum step.
5. **Partial-convergence acceptance (partial-convergence-acceptance, new technique)**: at the maximum iteration, proceed if the aerodynamic-state residual ratio is large.
6. Early termination on divergence: return immediately if `ϵ_abs > maxAbsErr || !isfinite`.

## Verification
`checkJac` → `compare_jacobians` analytic vs finite difference.

## Sources
- https://github.com/luizpancini/AeroBeams.jl/blob/285efa818b70a610ab5d2fcfbece14340ec4bb72/src/SystemSolver.jl
- https://github.com/luizpancini/AeroBeams.jl/blob/285efa818b70a610ab5d2fcfbece14340ec4bb72/src/Problem.jl
