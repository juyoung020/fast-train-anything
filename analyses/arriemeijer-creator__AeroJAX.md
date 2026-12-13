# arriemeijer-creator/AeroJAX analysis

## Overview
JAX real-time interactive 2D incompressible CFD (fractional step, RK3, WENO/limiters, LES, Brinkman obstacles) + LBM. CPU-optimized, differentiable. relevance: core.

## Speed claims
| Grid | Solver+render | Including diagnostics | Cell updates/s (estimated) |
|---|---|---|---|
| 512×96 | ~297 FPS | ~170 FPS | 1.46e7 |
| 1024×192 | ~131 FPS | ~91 FPS | 2.58e7 |
| 2048×384 | ~37 FPS | ~31 FPS | 2.91e7 |
(laptop CPU, README.md)

## Techniques
- **Whole-step jit + static arguments** (`solver/pure_functions/step.py` `step_pure`): only scheme, solver and grid kind are static → recompiled only when they change.
- **Fixed-count scan solvers** (`pressure_solvers/multigrid_solver.py`): Jacobi, smoother and V-cycle are all `lax.scan`, convergence is a bool in the carry + `lax.cond`, with a sqrt-free squared-residual comparison. Pitfall: under vmap, cond becomes select and the savings vanish (estimated).
- **PID adaptive dt** (`dt_controller.py`): divergence target 1e-4, integral clamp, multiplier 0.5~2, halve on non-finite.
- **FFT/DCT/DST Poisson** (`FFT.py`).
- **Neural-operator pressure solver** (`neural_operators/`, optax+vmap training): swapped in at run time.
- **Separate solver, render and metric threads, zero-copy shared buffers**.

## Verification
- Ghia LDC comparison (`validation/ldc_validator.py`). The README states CL/CD cannot be trusted quantitatively.

## Anti-patterns
- Diagnostics cut FPS substantially → the metric frequency must be limited in the hot loop.

## Sources
- https://github.com/arriemeijer-creator/AeroJAX/blob/9e4fa16d5faa7b711ed546be19afad5806562430/solver/pure_functions/step.py
- https://github.com/arriemeijer-creator/AeroJAX/blob/9e4fa16d5faa7b711ed546be19afad5806562430/pressure_solvers/multigrid_solver.py
- https://github.com/arriemeijer-creator/AeroJAX/blob/9e4fa16d5faa7b711ed546be19afad5806562430/solver/pure_functions/dt_controller.py
- https://github.com/arriemeijer-creator/AeroJAX/blob/9e4fa16d5faa7b711ed546be19afad5806562430/pressure_solvers/FFT.py
- https://github.com/arriemeijer-creator/AeroJAX/blob/9e4fa16d5faa7b711ed546be19afad5806562430/README.md
