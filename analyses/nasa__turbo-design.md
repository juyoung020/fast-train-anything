# nasa/turbo-design analysis

- Commit 4be23d16d82d7d7264821f038937ba233cac7204 / 115 stars / Python (+ notebooks) / relevance: partial

## Overview
Solves streamlines per row of axial turbines and compressors with the radial equilibrium equation, and gets efficiency by CSV-interpolating (`LossInterp`) loss correlations (Ainley-Mathieson, Kacker-Okapuu, Craig-Cox, Traupel, Lieblein, etc.). A centrifugal compressor solver is separate. It is not directly related to speeding up training, but it has convergence checks and relaxation for iterative solves and an anti-pattern of creating objects inside the RHS.

## Speed claims
None.

## Techniques
1. **Recheck the physical residual after a bracketed root** (`centrifugal/solver.py` `_solve_coupled_meridional_velocity`): saying the xtol of brentq is only the width of the Cm interval, it recomputes the relative mass-flow residual at the returned root and raises a `NotConverged` exception if it exceeds `residual_tol` (1e-8).
2. **Relaxed outer iteration** (`turbine_spool.py` `solve_massflow_for_power`): relax 0.7, upper and lower clipping, relative tolerance 1e-3, up to 8 iterations.
3. **Streamline warm start** (`solve_radeq.py` `adjust_streamlines`): streamline positions are rearranged by mass-flow fraction and used in the next iteration.
4. The compressor target pressure ratio uses a `minimize_scalar(method="bounded")` 1D search.

## Anti-patterns
```python
def ode_radeq_streamtube(r, y):
    phi = interp1d(row_radius, row.phi)(r)
    alpha = interp1d(row_radius, row.alpha2)(r)
    ...
    dVm_dr = float(interp1d(row_radius, np.gradient(row.Vm, row_radius))(r))
```
The interpolators and gradients are recreated at every RHS call. Build the interpolator once and pass it as a closure.

## Use in training
For iterative solves inside an environment, use these three as the default: (a) a residual-based convergence check, (b) relaxation + clipping, (c) warm start from the previous solution.

## Sources
- https://github.com/nasa/turbo-design/blob/4be23d16d82d7d7264821f038937ba233cac7204/turbodesign/centrifugal/solver.py
- https://github.com/nasa/turbo-design/blob/4be23d16d82d7d7264821f038937ba233cac7204/turbodesign/turbine_spool.py
- https://github.com/nasa/turbo-design/blob/4be23d16d82d7d7264821f038937ba233cac7204/turbodesign/radeq.py
- https://github.com/nasa/turbo-design/blob/4be23d16d82d7d7264821f038937ba233cac7204/turbodesign/solve_radeq.py
