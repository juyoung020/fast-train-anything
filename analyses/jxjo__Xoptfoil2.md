# jxjo/Xoptfoil2

## Overview
A Fortran airfoil optimizer. It searches design variables of shape functions (Bezier, B-spline, Hicks-Henne) with PSO + simplex, with the objective being Xfoil viscous analysis. A practical example of handling expensive black-box evaluations with parallelism, early termination and warm starts.

## Speed claims
None (documentation: one thread per particle running Xfoil analysis).

## Techniques
1. **Dynamically scheduled parallel evaluation**: `particle_swarm.f90` `!$omp do SCHEDULE(DYNAMIC)`: Xfoil is not run when geometric constraints fail, so evaluation time varies greatly, which makes it faster than static partitioning (comment).
2. **Cheap feasibility pre-check + slow-down retry**: `eval_design_is_valid`, up to 3 times, speed ×0.8.
3. **Boundary-layer warm start**: `xfoil_driver.f90::run_op_points`: `xfoil_init_BL` only at the first point, flap changes, non-convergence and direction reversal.
4. **Non-convergence retry**: `try_fix_unconverged`: Re ×0.99, outlier check, success/failure statistics (omp atomic).
5. **Early termination**: `exit_if_unconverged=.true.` during optimization.
6. **Per-particle deterministic random numbers**, **constant-inertia profiles** (quick/exhaustive).

Use in training: dynamic work distribution for parallel CPU environment rollouts, early stopping of failing candidates, and warm starts of the inner solve.

## Verification
- `src/fortran/test_cases/*.f90`.

## Sources
- https://github.com/jxjo/Xoptfoil2/blob/5a10807f06662d1519bbfa1f995cc3f7f03a0016/src/fortran/particle_swarm.f90
- https://github.com/jxjo/Xoptfoil2/blob/5a10807f06662d1519bbfa1f995cc3f7f03a0016/src/fortran/xfoil_driver.f90
- https://github.com/jxjo/Xoptfoil2/blob/5a10807f06662d1519bbfa1f995cc3f7f03a0016/src/fortran/eval.f90
- https://github.com/jxjo/Xoptfoil2/blob/5a10807f06662d1519bbfa1f995cc3f7f03a0016/docs/run_xoptfoil2/cpu_threads.md
