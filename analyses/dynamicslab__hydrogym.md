# dynamicslab/hydrogym analysis

## Overview
An RL benchmark for fluid control. Backends: Firedrake (FEM), MAIA (LBM/FV), NEK5000/NekRS, JAX and JAX-Fluids. Commit `11cf577`.

## Speed claims
| Claim | Source |
|---|---|
| The direct Poisson solve is about 10~20x faster than BiCGStab | hydrogym/jax/solvers/channel_fd.py module docstring |
| M simulations advance M-fold at the time of one simulation per action | hydrogym/nekrs/multisim.py |

## Techniques
1. **Separable direct Poisson solve** `_DirectPoisson.solve`: horizontal FFT → per-mode vertical tridiagonal Thomas (lax.scan forward/backward). The zero mode uses a row-replaced inverse, and the pinned pressure uses a compatibility condition. Stable in fp32.
2. **Substep scan** `envs/channel_fd.py` `lax.scan(body, st0, None, length=self.nsteps)`.
3. **Constant precomputation** `jax.ensure_compile_time_eval()`: eigenvalues and inverse matrices outside the tracer.
4. **warm start + stop_gradient** `_solve_bicgstab`.
5. **MPMD multi-simulation VecEnv** `nekrs/multisim.py`: all of step_async → all of step_wait.
6. vmap/jit wrapper `jax/env_core.py`.

## Verification
DNSLab sparse matrices reproduced down to rounding (claimed), container solver test scripts.

## Anti-patterns
fp32 BiCGStab gives breakdown/NaN → rejected. 0/0 for a zero right-hand side.

## Sources
- https://github.com/dynamicslab/hydrogym/blob/11cf5773b7c39cdf866bc8caf385a0612337ec07/hydrogym/jax/solvers/channel_fd.py
- https://github.com/dynamicslab/hydrogym/blob/11cf5773b7c39cdf866bc8caf385a0612337ec07/hydrogym/jax/env_core.py
- https://github.com/dynamicslab/hydrogym/blob/11cf5773b7c39cdf866bc8caf385a0612337ec07/hydrogym/nekrs/multisim.py
