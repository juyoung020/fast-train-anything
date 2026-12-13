# turbo-sim/pysolver_view

## Overview
A Python package that wraps nonlinear systems of equations (LM, Powell hybrid, Newton, Gauss-Newton) and constrained optimization (SLSQP, Pounce IPM/SQP, pygmo) in an object-oriented problem definition, with convergence history, KKT diagnostics and evaluation-count accounting. Its direct relevance to training speedups is small, but "removing re-evaluation at the same point" and "fair timing experiment design" are highly reusable. relevance: partial.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| (none) | - | The results table (RESULTS.md) is a generated artifact, so it is not in the tree |

## Techniques
### 1. Same-point re-evaluation cache (objective-memo-cache)
- Bottleneck: objective, constraint and gradient callbacks call the model several times with the same x
- Location: `src/pysolver_view/optimization/evaluation.py` `OptimizationEvaluation._evaluate_fitness`
```python
if use_cache and self.cache["x"] is not None and np.array_equal(point, self.cache["x"]):
    return self.cache["fitness"].copy()
```
- Pitfalls: exact comparison, not tolerance-based. Keep FD and complex-step probes from using the wrong cache.
- Use in training: in simulation-based reward/parameter optimization, make it one call per point.

### 2. Jacobian column equilibration (jacobian-column-equilibration, new)
- `roots/solvers/scaling.py` `JacobianScaling.update`: log-space column norms, referenced to the median of the first Jacobian, updating only the maximum so the coefficients decrease monotonically, clipped to [√eps, 1/√eps].
- Effect: improves the condition number of problems with mixed units (K vs Pa). No numbers published.

### 3. Rigorous timing experiment (interleaved-ab-measurement, amdahl-split-timing)
- `docs/development/timing.md`: randomized, interleaved 21 rounds, batch 5, warm-up 3, BLAS single thread (before NumPy import), separate clean runs and instrumented runs, solver overhead = total instrumented time - residual - Jacobian.
- The principle of reporting native kernel time as "none" rather than writing 0.

### 4. Evaluation budget and domain error (eval-budget-domain-error, new)
- `roots/solvers/evaluation.py` `ModelEvaluator.residual`: BudgetExhausted when the nfev budget is exceeded, DomainError for non-finite residuals.

## Verification and measurement
- Cross-check native/wrapper solutions with an independent KKT and feasibility audit, check the analytic Jacobian against central differences, and run post-hoc physical monotonicity checks.

## Anti-patterns
- Reporting time with instrumentation on as the total time (the repository explicitly avoids this).

## Sources
- https://github.com/turbo-sim/pysolver_view/blob/6826078ae0901e24782a804d05c90a993bec476c/src/pysolver_view/optimization/evaluation.py
- https://github.com/turbo-sim/pysolver_view/blob/6826078ae0901e24782a804d05c90a993bec476c/src/pysolver_view/roots/solvers/scaling.py
- https://github.com/turbo-sim/pysolver_view/blob/6826078ae0901e24782a804d05c90a993bec476c/src/pysolver_view/roots/solvers/evaluation.py
- https://github.com/turbo-sim/pysolver_view/blob/6826078ae0901e24782a804d05c90a993bec476c/docs/development/timing.md
