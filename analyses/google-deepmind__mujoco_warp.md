# google-deepmind/mujoco_warp — MuJoCo's Warp GPU port

## Overview
DeepMind+NVIDIA, part of Newton. Throughput oriented (the documentation states that single-step latency is better on CPU MuJoCo). Based on seed notes (work/seed_repo_notes), with the solver and warp_util sources re-checked.

## Speed claims
| Source | Value | Condition |
|---|---|---|
| benchmarks/README.md output example | humanoid 2,729,192 steps/s | nworld 8192, hardware not stated |

## Techniques
1. **Whole-step CUDA graph** (`cli.py::unroll`).
2. **Conditional graph nodes**: `wp.capture_while(nsolving, while_body=_solver_iteration, …)`, sleep/wake with `wp.capture_if`. Kernels inside a conditional graph use `@cache_kernel`.
3. **Tail-world megakernel**: when the remaining worlds ≤ resident capacity (`block_size*min_grid_size // block_dim`), a world=block megakernel runs the iteration loop inside the kernel. `MEGAKERNEL_THREADS_PER_SM = 512` (16 blocks×32 → 128 registers; without the limit 255 registers, half the blocks). Four changed J rows at a time are staged in shared memory.
4. **Occupancy-based threads per world** (`efc_threads_per_world`): 6 waves, multiples of a warp.
5. **Kernel fusion, simultaneous evaluation of 3 alphas, lazy loading**; `fuse_jv = nv <= 50 and …`, otherwise jv on a side stream. **Failure case**: the EFC shared-memory cache had no effect.
6. **Tolerances accounting for fp32 noise** (`gtol_accept = max(gtol, _ALPHA_NOISE_EPS*|q1|)`).
7. **Fixed-capacity contact pool + atomic append + overflow check**.
8. **dense/sparse, tile Cholesky, 32×32 block Cholesky**.

## Verification
CPU parity (`forward_test.py`), bit determinism (`determinism_test.py`), kernel_analyzer, CPU runner CI.

## Anti-patterns
- Summing times after synchronizing every step mixes latency into throughput.
- A shared-memory cache is not always a gain (rejected by measurement).

## Sources
- https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/solver.py
- https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/warp_util.py
- https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/collision_driver.py
- https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/forward.py
- https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/benchmarks/README.md
