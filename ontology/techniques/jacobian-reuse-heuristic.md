# Modified Newton (JacobianReuse) adaptively reuses Jacobian and LU factorization by residual reduction rate, age, and size thresholds (`jacobian-reuse-heuristic`)

- Category: `linear-algebra`
- Bottleneck: `algorithmic-complexity`, `iteration-count`, `wallclock-eval-cost`
- Repositories: 4

Also known as: Adaptively reuse the Jacobian and LU factorization by modified Newton (JacobianReuse) according to residual-reduction rate, age and size threshold / Decide Jacobian and W-matrix recomputation only by γdt change rate, convergence failure and age / Newton chord that separately skips structural/aero Jacobian updates when convergence rate (previous/current residual) is above a threshold / Recompute linear-system setup (Jacobian, preconditioner) at most every 20 steps or only when gamma changes a lot

## Cases

### [SciML/NonlinearSolve.jl](../../analyses/SciML__NonlinearSolve.jl.md)

- Evidence: [lib/NonlinearSolveFirstOrder/src/jacobian_reuse.jl · JacobianReuse](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveFirstOrder/src/jacobian_reuse.jl), [lib/NonlinearSolveFirstOrder/src/jacobian_reuse.jl · JACOBIAN_REUSE_SIZE_CUTOFF](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveFirstOrder/src/jacobian_reuse.jl)
- Use in training: Greatly reduces Jacobian evaluation and LU factorization cost near convergence in Newton iterations of implicit physics integrators, DAE initialization and nonlinear MPC.
- Pitfalls: In regions with a state-dependent StatefulJacobianOperator or strong nonlinearity, reuse degrades convergence, so recompute immediately when max_residual_ratio is exceeded or max_age is reached
- Pitfalls: For small systems under dimension 16, LU refactorization cost is small and the loss from extra convergence iterations exceeds the reuse gain, so a size threshold (JACOBIAN_REUSE_SIZE_CUTOFF = 16) is needed

```
const JACOBIAN_REUSE_SIZE_CUTOFF = 16
# Concrete policy type so runtime size check stays type-stable;
# max_age = 10, max_residual_ratio = 0.1; disables on StatefulJacobianOperator
```

### [SciML/OrdinaryDiffEq.jl](../../analyses/SciML__OrdinaryDiffEq.jl.md)

- Evidence: [lib/OrdinaryDiffEqDifferentiation/src/derivative_utils.jl · do_newJW, _rosenbrock_jac_reuse_decision_alg](https://github.com/SciML/OrdinaryDiffEq.jl/blob/fff26e8ae9f8e659f7bd40fe3898d585eac84afb/lib/OrdinaryDiffEqDifferentiation/src/derivative_utils.jl)
- Use in training: In implicit-integration sims, avoid Jacobian factorization every step and refactor only when dt changes a lot
- Pitfalls: For linear systems J is unchanged so only W is re-shifted at O(n²), non-adaptive mode refactors every step
- Pitfalls: DAE separates dF/du and dF/d(du), so only W is recomputed without recomputing J even if cj changes

```
smallstepchange = abs(iγdt / W_iγdt - 1) <= get_new_W_γdt_cutoff(nlsolver)
jbad = nlsolver.status === TryAgain && smallstepchange
wbad = (!smallstepchange) || (isfs && errorfail) || nlsolver.status === Divergence
# Rosenbrock: recompute when |dtgamma/last_dtgamma - 1| > jac_reuse_gamma_tol(0.03) or max_jac_age is exceeded
```

### [llnl/sundials](../../analyses/llnl__sundials.md)

- Evidence: [src/cvode/cvode_impl.h · MSBP_DEFAULT 20 (max steps between lsetup calls), DGMAX_LSETUP_DEFAULT](https://github.com/llnl/sundials/blob/312fc0f3684f27209ca9dc9249d194436eb41a7a/src/cvode/cvode_impl.h), [src/cvode/cvode_ls.c · msbj = CVLS_MSBJ, dgmax_jbad, CVodeSetJacEvalFrequency](https://github.com/llnl/sundials/blob/312fc0f3684f27209ca9dc9249d194436eb41a7a/src/cvode/cvode_ls.c)
- Use in training: In implicit-integration envs, reuse Jacobians and factorizations across steps to cut step cost.
- Pitfalls: If stiffness changes fast, Newton fails to converge with a stale Jacobian -> re-setup

### [luizpancini/AeroBeams.jl](../../analyses/luizpancini__AeroBeams.jl.md)

- Evidence: [src/SystemSolver.jl · skipJacobianUpdate / skipAeroJacobianUpdate (minConvRateJacUpdate)](https://github.com/luizpancini/AeroBeams.jl/blob/285efa818b70a610ab5d2fcfbece14340ec4bb72/src/SystemSolver.jl)
- Use in training: In per-step Newton solves, reuse expensive Jacobians (especially aero derivatives) while convergence is good to cut step cost
- Pitfalls: Threshold (>1) must be designed so updates resume when convergence slows

```
s.convRate = s.ϵ_abs_previous / s.ϵ_abs
if method == :NewtonChord && s.iter > 1
    s.skipJacobianUpdate = s.convRate > minConvRateJacUpdate
    s.skipAeroJacobianUpdate = s.convRate > minConvRateAeroJacUpdate
```

