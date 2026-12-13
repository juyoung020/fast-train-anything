# Genesis-Embodied-AI/Genesis — general-purpose robot GPU simulator

## Overview
Rigid bodies (MuJoCo-compatible constraint solver), MPM, SPH, FEM, PBD and IPC coupling on one platform. Kernels are written in the DSL `quadrants` (`qd`) forked from Taichi. The rigid-body constraint solver (`constraint/solver.py`, 6 thousand lines) is the main optimization site.

## Speed claims
No figures in the current README. Performance is measured by `tests/benchmarks/test_rigid.py` on every commit and posted to a wandb table.

## Techniques
### 1. Register-tiled Cholesky + compressed lower-triangle shared memory (register-tiled-cholesky, smem-row-padding)
- Tile width: `16 if (n_dofs <= 16 or 32 < n_dofs <= 48) else 32`. At 33~48 DOF, two 32-wide tiles leave most lanes idle, so 16 is used.
- `sh_L` stacks only the lower-triangle blocks vertically, and avoids bank conflicts with `(n_rows+1)` columns (1 column of padding).
- One launch per island-size class (`island_tile_caps`: doubling from the first cap, the last bounded by the shared-memory limit). Islands over the limit take the global-memory path (compiled only when needed).
- Block left-looking: column block k reads its own H block once and overwrites it with L, so no second buffer is needed. Tile width = subgroup, so it runs in lockstep without block synchronization.
- On pivot failure, the partial factorization is discarded and retried up to 12 times with `H + shift*diag(H)`, so the accepted L is always an exact SPD factorization.
- Indefiniteness is decided with `qd.simt.subgroup.any_true_tiled` (warp vote).

### 2. Lane-distributed triangular solve (lane-distributed-triangular-solve)
Lane tid holds `tid + i*TILE` rows in the register array `x`; the lane owning row j solves and broadcasts, and the others remove its contribution by FMA. Forward/backward direction is decided at compile time with `qd.static(range(2))`, giving one update per step.

### 3. Compile-time constant configuration (compile-time-branching)
Dozens of flags in `RigidConfig` (compile-time configuration), such as friction cone type, torsional/rolling, single-island or not, model-info placement, cooperative kernel and Jacobi equilibration, are branch-eliminated with `qd.static`. With `is_single_island` the DOF count becomes a compile-time constant and the loop trip count is fixed. Kernels are disk-cached with `@qd.kernel(fastcache=True)`.

### 4. Memory layout
- Default: field `(…, ENVS)`, with the env axis innermost (coalesced when thread = env).
- Only arrays for cooperative kernels (block = env) are env-first (`enable_constraint_env_first`).
- Model constants have a single copy without an env axis when `batch_*_info` is off (shared-model-params-unbatched).
- The Hessian, the largest array, reuses the register-tiled mass-matrix scratch (`_binds`).

### 5. Tree-level parallelism (tree-level-parallel-sweep)
FK and inverse dynamics tree traversal level by level, 8 lanes per env (`level_sweep_n_lanes`), 4 envs per block.

### 6. Hibernation
Links below the velocity threshold for 10 consecutive steps are put to sleep. Off in differentiation mode.

## Verification and measurement
`run_benchmark`: after finishing CUDA initialization with 1 step + sync, a 20 s warmup, 5 s recording, `runtime_fps = steps × n_envs / t`. A comment records that before this handling, g1_fall showed a spurious regression of over 50%. Options are mapped per commit timestamp to keep the same scene as past releases.

## Anti-patterns
- If cold start is mixed into the warmup time budget, the recording interval measures slow steps.

## Sources
- https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/genesis/engine/solvers/rigid/constraint/solver.py
- https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/genesis/engine/solvers/rigid/data.py
- https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/genesis/engine/solvers/rigid/rigid_solver.py
- https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/tests/benchmarks/test_rigid.py
