# ImperialCollegeLondon/FENIAX

## Overview
JAX nonlinear eigenmodal aeroelastic solver. Takes a Nastran linear model and solves geometrically nonlinear flight dynamics as modal-coordinate ODEs, running load cases concurrently on the GPU with vmap+shard. Training view: a real example of "hundreds of simulations that differ only in parameters, at once".

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| 512 gust cases in 38 s | README.md | A100, FP64 |
| 256 steady maneuver cases in 14 s | README.md | HW not stated |
| 300 modes, 8 loads×11 increments in 24 s | README.md | A100 |
| 100x or more versus Nastran | README.md | wingSP free dynamics |

## Techniques
1. **vmap over the case axis**: `intrinsic/dynamicShard.py::main_20g21_3`: for each input (rho, u, gust length, strength), the aerodynamic matrix scaling, gust GAF and ODE solve are one function, `jax.vmap`.
2. **Device mesh distribution**: `systems/intrinsicShard.py` `NamedSharding(mesh, P('x'))`, CPU uses `xla_force_host_platform_device_count`.
3. **scan RK4** — `systems/sollibs/runge_kutta.py::rk4`.
4. **Eigenmodal ROM**: `intrinsic/dq_common.py` Γ1 and Γ2 precomputed quadratic coupling with einsum.
5. **AD sensitivity**: `dynamicAD.py`, FD comparison.

## Verification and measurement
- Comparison against Nastran sol 400, AD vs FD, examples = CI. Wall-clock + CPU time logged. Two benchmark config files.

## Anti-patterns
- Commented-out jit decorators scattered around. FP64 by default.

## Sources
- https://github.com/ImperialCollegeLondon/FENIAX/blob/710b94981eb4e0101a35a6953b5c243219f16be4/README.md
- https://github.com/ImperialCollegeLondon/FENIAX/blob/710b94981eb4e0101a35a6953b5c243219f16be4/feniax/intrinsic/dynamicShard.py
- https://github.com/ImperialCollegeLondon/FENIAX/blob/710b94981eb4e0101a35a6953b5c243219f16be4/feniax/systems/intrinsicShard.py
- https://github.com/ImperialCollegeLondon/FENIAX/blob/710b94981eb4e0101a35a6953b5c243219f16be4/feniax/systems/sollibs/runge_kutta.py
- https://github.com/ImperialCollegeLondon/FENIAX/blob/710b94981eb4e0101a35a6953b5c243219f16be4/feniax/intrinsic/dq_common.py
