# meco-group/impact

## Overview
An NMPC toolchain (Florez et al., IFAC 2023). On top of rockit, an MPC specification API, a YAML model loader, and "artifact" export: CasADi C code + wrapper C API + Simulink S-function + ROS 2 package + CMake. Most performance techniques are in code generation, build and the warm-start API.

## Speed claims
None.

## Techniques
| id | Location | Gist |
|---|---|---|
| model-codegen-compiled-solver | `impact/mpc.py` `MPC.export` | The whole OCP function (`ocpfun`) is C-generated with `CodeGenerator`. Falls back to `.casadi` serialization if that fails |
| build-mode-optimization-flags | Same place | `standard=-O1` (default!), `release=-O3`, `release_native=-O3 -march=native` |
| cse-symbolic-codegen | `MPC.add_model` | ode/alg/output CSE together with `casadi.cse` |
| hotstart-coldstart-freshstart-api | Generated C template | Copy the previous solution / reset duals / nominal trajectory |
| inject-solver-runtime-stats | `MPC.patch_codegen` | Runtime statistics based on `clock()` in generated code, `return -100` on QP failure |

```python
cg = CodeGenerator(name+"_codegen", options)
cg.add(ocpfun); cg.generate(build_dir_abs+os.sep)
```

## Pitfalls
- `hotstart_symbol = lam_g` is overwritten with `MX(0,1)` on the next line → there is actually no dual warm start. The hotstart copies without shifting.
- Default build mode -O1.
- `clock()` is CPU time.

## Use in training
When using an MPC expert for RL rollouts and imitation-learning data generation, use the generated C library + release build + hotstart, and filter out failed samples with the returned runtime/status.

## Sources
- https://github.com/meco-group/impact/blob/f658034303766f73b92fe3517a38b0f7e50bb945/impact/mpc.py
- https://github.com/meco-group/impact/blob/f658034303766f73b92fe3517a38b0f7e50bb945/README.md
