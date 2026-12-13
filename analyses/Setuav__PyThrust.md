# Setuav/PyThrust

## Overview
Operating-point analysis of electric propulsion (propeller, motor, battery). relevance: partial: no speed numbers, but the **batched root-finding structure** is worth referring to.

## Speed claims
None.

## Techniques
1. **Batched bracketing + masked Illinois regula falsi** (`pythrust/propeller/bem.py::solve_stations`): all stations are evaluated on a 64-point grid to get a sign-change bracket (the root closest to non-induced flow); then an active mask updates all at once for up to 60 iterations with tol 1e-14, and failures are NaN + converged=False.
2. **np.where mask + any() early exit**.
3. **Physical-limit bracket** (`pythrust/propulsion/solver.py`): rpm_min = maximum advance ratio, rpm_max = KV×voltage×throttle, brentq, failures become infeasible points.

## Verification
`tests/test_golden.py`: commit 489e7ab fixes output REL_TOL at 1e-9. Comparison tests against QPROP and APC data.

## Anti-patterns
None (per-operating-point brentq is a scalar Python loop; estimated: a bottleneck in large sweeps).

## Sources
- https://github.com/Setuav/PyThrust/blob/2cf072e0457d9824e4ba0797fa828ce1e2243ae0/pythrust/propeller/bem.py
- https://github.com/Setuav/PyThrust/blob/2cf072e0457d9824e4ba0797fa828ce1e2243ae0/pythrust/propulsion/solver.py
- https://github.com/Setuav/PyThrust/blob/2cf072e0457d9824e4ba0797fa828ce1e2243ae0/tests/test_golden.py
