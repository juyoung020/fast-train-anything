# RocketPy-Team/RocketPy

## Overview
Rocket 6-DOF trajectory simulation (1.2k stars, Python). No GPU or JIT. Event handling and Monte Carlo reproducibility techniques are a reference for training environment design.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| time_overshoot greatly improves run time in some cases | rocketpy/simulation/flight.py | No numbers |

## Techniques
1. **Event overshoot + dense output interpolation**: `Flight` with `time_overshoot=True`, parachute and sensor times are not inserted as forced nodes, and are evaluated with `solver.dense_output()`.
2. **Index-derived seeds**: `monte_carlo.py`, same results in serial and parallel.
3. **Resumable log**: checked against completed indices.
4. **Multiprocess dynamic queue**: `__run_in_parallel`.
5. **Interpolation index bisect/searchsorted**: `mathutils/_calc/polation_1d.py`.

## Verification and measurement
- Monte Carlo unit tests are very dense (seeds, worker termination, completeness).

## Anti-patterns
- Per-worker seeds (past) → dependence on the number of workers.

## Sources
- https://github.com/RocketPy-Team/RocketPy/blob/d703905101a7019ef54cc455af28d2dcff6b5dc2/rocketpy/simulation/flight.py
- https://github.com/RocketPy-Team/RocketPy/blob/d703905101a7019ef54cc455af28d2dcff6b5dc2/rocketpy/simulation/monte_carlo.py
