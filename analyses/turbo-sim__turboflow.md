# turbo-sim/turboflow analysis

- Repository: https://github.com/turbo-sim/turboflow (MIT, 59 stars), commit read `cd4b28be`
- Relevance: partial. No GPU or parallel speedups. The core is the numerical strategy of **solving nonlinear systems reliably in few iterations**.

## Overview
A meanline model of axial turbines (and centrifugal compressors). It ties loss, deviation and choking submodels into residual equations, solves performance with scipy `root` (hybr/lm), and uses the same model as is in SLSQP/IPOPT/SNOPT design optimization. Fluid properties call CoolProp HEOS directly.

## Speed claims
| Claim | Source | Figure |
|---|---|---|
| The equation-oriented formulation is more reliable and computationally efficient than the sequential (nested iteration) formulation | paper/paper.md | No numbers |

## Techniques
1. **Equation-oriented simultaneous solution** (`equation-oriented-simultaneous-solve`)
   - Bottleneck: in sequential models, inner iterations (choking, loss) are nested stage by stage, and the number of evaluations explodes.
   - Implementation: `compute_single_operation_point` of `performance_analysis.py`, with the choking condition also returned as a residual from `choking_criterion.evaluate_choking`.
   - Use in training: merge the inner loops of trim and equilibrium computations into one residual and solve with a single Newton solve.
2. **Warm start from the nearest operating point's solution** (`solver-warm-start`)
   ```python
   max_val = max(abs(value_1), abs(value_2), delta)
   deviation = abs(value_1 - value_2) / max_val
   return np.linalg.norm(deviation_array)
   ```
   - Distance is measured by the 2-norm of relative differences, and only the angle (alpha_in) is divided by 90 degrees. Pitfall: it scans all previous points linearly.
3. **Retry with several initial guesses x several solvers** (`multi-solver-multi-guess-fallback`): if the specified solver fails, switch hybr↔lm, and if that still fails, move on to the next initial guess.
4. **Take the LHS sample with the smallest residual as the initial guess** (`lhs-initial-guess-screening`): before running the solver, only the residual norm is evaluated cheaply to choose. Design optimization uses the same LHS as multi-start points (`design_optimization.py` `multistarts`).
5. **Normalizing unknowns by physical reference values** (`decision-variable-scaling`): velocity by the exit velocity v0, entropy by (s-s_min)/s_range, angles divided by their range (`scale_values`).
6. **Skip re-evaluation cache for the same x** (`objective-memo-cache`): `OptimizationSolver.fitness/gradient` compares with the previous x through `np.array_equal`. Calls during finite differencing are handled separately with `called_from_grad` so they do not overwrite the cache.
7. **Complex-step differentiation** (`complex-step-derivative`): no cancellation error even at step eps. Default step for forward differences sqrt(eps), for central differences eps^(1/3).
8. **Smooth max/min** (`smooth-max-min-approximation`): three methods, logsumexp/boltzmann/p-norm.

## Verification and measurement
- Compared to 10 significant digits against per-OS regression data (`tests/regression_data_{linux,windows}`).
- The convergence history records grad_count, func_count, func_count_total (including finite differences) and the residual norm, and elapsed time is measured with `perf_counter`.

## Anti-patterns
- Platform differences are absorbed by keeping separate reference data per OS rather than by tolerances.
- A bare `except` in LHS evaluation swallows the cause of failures.
- Nearest-point search is O(n), so as operating points accumulate the total becomes O(n^2).

## Sources
- https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/turboflow/axial_turbine/performance_analysis.py
- https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/turboflow/pysolver_view/optimization.py
- https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/turboflow/pysolver_view/numerical_differentiation.py
- https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/turboflow/math.py
- https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/paper/paper.md
- https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/tests/test_performance_analysis.py
