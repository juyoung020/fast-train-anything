# ECLIPSE-AI4Science/gradsolve

## Overview
JAX GPU ODE ensemble solver with exact backward gradients. Fused CUDA (generated) and Warp kernels + pure-JAX replay adjoint. A model of training based on differentiable simulation.

## Speed claims
| Original text | Hardware | Condition |
|---|---|---|
| Lorenz ensemble backward gradient 5.6–14.1x cheaper than diffrax | A100/H100/RTX 4090 | FP64, same achieved error, diffrax's fastest checkpoint setting |

## Techniques
1. **Thread = trajectory, DIM as compile-time constant** (`kernels/tsit5_template.cu.in`): state array resident in registers, FSAL. `dispatch.py` `NVAR_CEILING=64`, engine routing via `DECISION_MAP`.
2. **Transposed SoA** `y0[i*n+tid]`.
3. **Warp = trajectory** (`cuda_rodas5p.build(layout="warp")`, opt-in).
4. **Launch merging** `parlaunch.py::build_parallel`, `onelaunch.py`: "two launches = sum of the slowest trajectories, one launch = the larger one".
5. **Record-replay adjoint** `solvers/tsit5_replay.py` (+rodas5p, vern7): record the dt column → replay with `lax.scan`. Valid only near the parameters.
6. **Code generation** `_codegen.py` (@TABLEAU@/@FIELD@), `_scalar_ir.py`, `_scalar_ad.py`, `_sparse_lu.py` (static pivot-free LU unrolling), `_lanes.py` residual check.
7. **Precision switch** fmad, `-DCHEAP_CTRL` (breaks bit equality).
8. **CPU build verification**: the same `.cu.in` as host main.

## Verification and measurement
- Oracle comparison, fmad and token-identity tests. Benchmark matches achieved error + interpolation, takes the best value excluding warm-up, and separates kernel/API/recording costs.

## Anti-patterns
- Directly differentiating the adaptive loop.

## Sources
- https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/kernels/tsit5_template.cu.in
- https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/dispatch.py
- https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/parlaunch.py
- https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/solvers/tsit5_replay.py
- https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/benchmarks/README.md
