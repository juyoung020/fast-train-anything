# Convergence judged on the target quantity (e.g. force) (`objective-based-convergence`)

- Category: `convergence-control`
- Bottleneck: `iteration-count`, `wallclock-eval-cost`
- Repositories: 6

Also known as: Decide convergence by force coefficient stability instead of residual (forces_tol 1e-4) / Dual termination on gradient norm + relative plateau over the last past iterations, with a separate conservative preset / Newton termination by abstol and reltol (relative to the first update) + round-off stagnation (tol_round, max_round) / Stop via controlDict stopAt->writeNow when the Cd standard deviation over the trailing 60-iteration window is < max(0.002, 0.005·|mean Cd|) / Terminate normalized-gradient Adam on objective stagnation (patience) / Triple convergence criterion - force residual, displacement increment and iteration limit

## Cases

### [ONSAS/ONSAS](../../analyses/ONSAS__ONSAS.md)

- Evidence: [src/core/convergenceTest.m · convergenceTest](https://github.com/ONSAS/ONSAS/blob/20ff7941dba283810d8b9dd035e18c07a2a81d23/src/core/convergenceTest.m)
- Use in training: Judge inner Newton loop termination by relative force and relative displacement, and count limit hits separately.
- Pitfalls: Reaching the maximum iterations also proceeds with booleanConverged=1 (warning only) - risk of silent non-convergence

```
logicDispStop = (normadeltau < (normaUk * stopTolDeltau));
logicForcStop = (deltaErrLoad < ((normFext + (normFext < stopTolForces)) * stopTolForces)) * (deltaErrLoad > 0);
```

### [OwenTWebb/slipstream](../../analyses/OwenTWebb__slipstream.md)

- Evidence: [backend/app/runner.py · Runner._converged / _settled / _request_stop](https://github.com/OwenTWebb/slipstream/blob/11a127cfa138ca7a73b39753df79719809ca4c9b/backend/app/runner.py)
- Effect: claim: Solve time reduced 30-40%; source: README.md; conditions: Conditions not stated
- Use in training: Use as automatic early stopping for training/evaluation loops - cut when the trailing-window variance of the target metric (eval return, loss) falls below an absolute/relative tolerance
- Pitfalls: No judgment before 40% of the iteration budget (avoids misjudging the initial transient)
- Pitfalls: Judge by the objective quantity (Cd), not residuals, so it stops when the output you actually need has converged

```
AUTOSTOP_WINDOW = 60; AUTOSTOP_ABS_TOL = 0.002; AUTOSTOP_REL_TOL = 0.005; AUTOSTOP_MIN_FRAC = 0.4
if it < cls.AUTOSTOP_MIN_FRAC * iterations or len(cd) < cls.AUTOSTOP_WINDOW: return False
return std < max(cls.AUTOSTOP_ABS_TOL, cls.AUTOSTOP_REL_TOL * mean)
new = re.sub(r"^(\s*stopAt\s+)\w+\s*;", r"\1writeNow;", text, count=1, flags=re.MULTILINE)
```

### [PatWie/CppNumericalSolvers](../../analyses/PatWie__CppNumericalSolvers.md)

- Evidence: [include/cppoptlib/solver/progress.h · DefaultStoppingSolverProgress / ConservativeStoppingSolverProgress](https://github.com/PatWie/CppNumericalSolvers/blob/a675d14e43492a409bdd4df9621915f86afcbccd/include/cppoptlib/solver/progress.h), [README.md · Stopping criteria](https://github.com/PatWie/CppNumericalSolvers/blob/a675d14e43492a409bdd4df9621915f86afcbccd/README.md)
- Effect: claim: The conservative preset takes several times more evaluations on well-behaved problems; source: README.md; conditions: past=5, delta=1e-10
- Use in training: Offer early-stopping criteria as default/conservative presets and use the conservative one for problems with flat regions.
- Pitfalls: On problems with flat regions the default plateau criterion mistakes a mid-plateau for the minimum

```
Gradient norm. |g|_inf < 1e-5 * max(1, |x|_inf)
Plateau. The objective has moved by less than 1e-6 (relative to max(1, |f|)) over the last 3 iterations.
```

### [WIAS-PDELib/VoronoiFVM.jl](../../analyses/WIAS-PDELib__VoronoiFVM.jl.md)

- Evidence: [src/vfvm_solvercontrol.jl · abstol / reltol / tol_round / max_round](https://github.com/WIAS-PDELib/VoronoiFVM.jl/blob/0e89c506fe5e16a9313599b26735a85ffc9e140e/src/vfvm_solvercontrol.jl)
- Use in training: Stagnation-detection termination so residuals that cannot shrink further at the floating-point limit are not iterated forever.

### [giovannicatalani/jax-rans](../../analyses/giovannicatalani__jax-rans.md)

- Evidence: [src/jaxrans/core/config.py · ConvergenceConfig.forces_tol (default 1.0e-4)](https://github.com/giovannicatalani/jax-rans/blob/f3e67e8042f6993f1f1fccf4c7dc5b788c7f97c9/src/jaxrans/core/config.py)
- Effect: claim: RAE 2822 6000 → 940 iterations, 841 s → 57 s, same forces; source: CHANGELOG.md; conditions: A100
- Use in training: Cut inner solver iterations once the output quantities used for reward/evaluation stabilize.

### [the-dual-space/pysampling](../../analyses/the-dual-space__pysampling.md)

- Evidence: [src/pysampling/algorithms/riesz.py · RieszEnergySampling._sample](https://github.com/the-dual-space/pysampling/blob/e509d965bc01fdca76443475c8c714e09ee55817/src/pysampling/algorithms/riesz.py)
- Use in training: Judge training early stopping too by objective (validation metric) stagnation rather than normalized update size, and keep the best state.
- Pitfalls: Step-size-based termination on a normalized gradient never triggers

```
# (Normalized gradients keep the step size ~constant, so a step-size
# threshold would never trigger -- track the objective instead.)
if energy < best_energy - 1e-12: best, best_energy, stalled = X.copy(), energy, 0
else: stalled += 1; if stalled >= self.patience: break
```

