# PineTreeLabs/archimedes analysis

- Repository: https://github.com/PineTreeLabs/archimedes (GPL-3.0, 162 stars), commit read: `5a5b82dc`
- Relevance: core (model-based control, system identification, embedded deployment). No massive GPU parallelism.

## Overview
Pure functions written in NumPy syntax are traced into CasADi symbolic arrays and turned into a C++ computation graph; on that graph, automatic differentiation (sparse, forward/reverse), SUNDIALS ODE, root finding and optimization (IPOPT, its own LM, OSQP QP) are combined. Finally, the same graph is generated as malloc-free C and put onto STM32/Arduino (F-16 HIL, motor control, IMU filter tutorials).

## Speed claims
| Claim | Source | Figure |
|---|---|---|
| The computation graph runs efficiently in compiled C++ | README.md | No numbers |
| Small functions may gain nothing because of the NumPy↔CasADi conversion overhead | docs/source/under-the-hood.md | No numbers |
| scan is a fixed-size graph independent of loop length, so it is efficient for long loops | _control_flow.py docstring | No numbers |

## Techniques
1. **Whole-function tracing + cache keyed by shape, dtype and static arguments** (`jit-whole-step`, `static-args-recompile-guard`): `FunctionCache._specialize` caches a CasADi Function keyed by the tuple (argument shapes/dtypes, static argument values). The documentation also advises "put as much of the program as possible into one compile". Pitfall: for static arguments that cannot be hashed, the key is built with `str()`.
2. **SX vs MX** (`scalar-expression-graph-sx`): scalar-heavy RHS is built quickly with SX (a symbol per element), and outer functions that need interpolation, ODE and optimization nodes use MX.
3. **scan = fold node** (`scan-fold-constant-graph`)
   ```python
   # scan_func = specialized_func.func.mapaccum(length, {"base": unroll})
   scan_func = specialized_func.func.fold(length)
   ```
   - The graph size stays fixed even if the horizon grows. PEM (Kalman filter rollout) uses this approach.
4. **vmap is actually a serial scan** (`vmap-batching`, anti-pattern): the batch axis is raveled and then looped with scan. There is no parallel throughput gain.
5. **Solvers embedded in the graph** (`embed-solver-in-graph`): `integrator(method="cvodes")`, `interpolant(linear|bspline)`.
6. **Automatic selection of the sparse AD direction** (`sparse-ad-mode-selection`): `jac/grad/hess/jvp/vjp`.
7. **C code generation** (`graph-to-c-static-workspace`): builds `func_init/func_step` and arg/res/work structs. `_Static_assert` checks that the struct is contiguous, and `float_type` can also generate float32 code.
8. **LM: unconstrained Cholesky first, warm-starting OSQP only when a bound is crossed** (`lm-unconstrained-first-qp-fallback`).
9. **Kalman innovation-based PEM** (`pem-kalman-residual-sysid`): the innovation e from running EKF/UKF steps with scan is used as the residual and solved with LM/BFGS/IPOPT.
10. **hp adaptive mesh** (`hp-mesh-refinement`, experimental coco): splits only where the interval-midpoint residual is large.

Use in training: sim-to-real parameter calibration (PEM), reference controllers built by trim and linearization, and deploying policies and filters as C for MCUs.

## Verification and measurement
- Comparison with F-16 textbook verification values, trim and linearization matrices (`docs/source/tutorials/f16/test_f16.py`).
- Generated C files are compared with golden fixtures (`test/codegen`).
- CI runs pytest+coverage, mypy and ruff. There are no performance benchmarks.

## Anti-patterns
- Despite the name `vmap`, execution is serial.
- It claims performance but has no measured numbers.

## Sources
- https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/_core/_function/_compile.py
- https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/_core/_function/_control_flow.py
- https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/_core/_codegen/_templates/c_api.c.j2
- https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/optimize/_lm.py
- https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/sysid/_pem.py
- https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/docs/source/under-the-hood.md
