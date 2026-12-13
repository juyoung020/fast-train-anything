# nasa/condor analysis

- Commit 272b8d5c86e49f8fa5682433fca2d3ea6a3b3808 / 64 stars / Python / relevance: partial

## Overview
A math-modeling framework "for engineers" (NASA Ames, JOSS 2025). Declare `AlgebraicSystem`, `OptimizationProblem` and `TrajectoryAnalysis` like equations, and a CasADi symbolic backend connects them to IPOPT/SLSQP, rootfinders and SUNDIALS. Used for aircraft synthesis and orbit design.

## Speed claims
None.

## Techniques
1. **Warm start for iterative solves** (`solvers/casadi_warmstart_wrapper.py`): `last_x` is overwritten onto the initial values with per-variable flags. Common to nlpsol and rootfinder.
2. **Solution-point sensitivity callback**: the inner solve is made into a casadi.Callback, and `placeholder_jacobian` (and the Hessian) is evaluated at the last solution and given to the outer AD.
3. **Event zero localization** (`sweeping_gradient_method.py` `find_root`): builds a spline (order ≤3) from the latest up to 4 points, interpolates the event function and state, and runs brentq. `reset_step_after_event` initializes the first step size after the event.
4. **Sweeping gradient method (SGM)**: the forward solution is stored as piecewise splines (`ResultInterpolant`), and the adjoint across events is integrated backward.

## Anti-patterns
- When the sensitivity callback is `last_p != run_p`, the Jacobian is computed at the estimated initial value rather than the solution (marked as unresolved in a comment).

## Use in training
In a nested structure (outer training / inner solve), warm start + reuse of the last-solution sensitivity, and event times by interpolation.

## Sources
- https://github.com/nasa/condor/blob/272b8d5c86e49f8fa5682433fca2d3ea6a3b3808/src/condor/solvers/casadi_warmstart_wrapper.py
- https://github.com/nasa/condor/blob/272b8d5c86e49f8fa5682433fca2d3ea6a3b3808/src/condor/solvers/sweeping_gradient_method.py
- https://github.com/nasa/condor/blob/272b8d5c86e49f8fa5682433fca2d3ea6a3b3808/paper/paper.md
