# google-deepmind/mujoco — MuJoCo(CPU) + MJX(JAX)

## Overview
A general-purpose contact physics engine. The CPU core (float64, C), the JAX port MJX (`mjx/`), and the MJX-Warp shim (`mjx/mujoco/mjx/warp`). Based on seed notes, with the engine thread pool and MJX grouping sources additionally confirmed.

## Speed claims (doc/mjx.rst, one humanoid)
| Implementation | Hardware | Condition | steps/s |
|---|---|---|---|
| CPU | Apple M3 Max | testspeed, 2× core threads | 650K |
| CPU | AMD 3995WX 64 cores | Same | 1.8M |
| MJX-JAX | A100 | batch 8192 | 950K |
| MJX-JAX | TPU v5 8 chips | batch 16384 | 2.7M |
For a single scene, MJX is 10x slower. As the number of humanoids (contacts) grows, MJX slows down faster.

## Techniques
### 1. Lock-free spin thread pool (spin-atomic-threadpool, cacheline-aligned-work-slots): `src/engine/engine_thread.cc`
```cpp
struct alignas(64) WorkerSlot { std::atomic<int> cursor{0}; std::atomic<int> end{0}; };
// Dispatch: contiguous range per worker (L2 friendly) → flip the sign of signal_ + notify_all
RunTasks(0);                                          // the main thread works too
while (ndone_.load(acquire) < nthread) CpuPause();    // _mm_pause / ARM yield
// RunTasks: own slot first, then steal in (id+d)%n ring order, fetch_add(relaxed)
```
- `ndone_` and `signal_` are each `alignas(64)`. The user-facing `user_threadpool.cc` is a mutex+condvar queue: only the engine's internal hot path is lock-free.

### 2. Island decomposition (per-island-parallel-solve): `engine_island.c`
Islands by union-find (`mj_dsuMerge`) and flood fill → per-island solves.

### 3. MJX per-type group vmap (group-by-type-vmap): `scan.py::flat/body_tree`
Group by the key (joint type, tree level) and run `vmap(f)` per group. Groups whose outputs are not needed are skipped.

### 4. MJX collision function grouping (collision-function-grouping): `collision_driver.py`
Key of geom type pair (+ hfield grid size, etc.) → batch per function, with static upper bounds from `max_contact_points` and `max_geom_pairs`.

## Anti-patterns
XLA is weak at branching and dynamic sizes, so it loses to hand-written kernels (Warp) in scenes with many contacts → moved to MJX-Warp.

## Sources
- https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/src/engine/engine_thread.cc
- https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/src/engine/engine_island.c
- https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/mjx/mujoco/mjx/_src/scan.py
- https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/mjx/mujoco/mjx/_src/collision_driver.py
- https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/doc/mjx.rst

## Addendum: mjBatch API and documentation guidance (batch_11 analysis)
5. **One mjData per thread + shared mjModel** (`doc/programming/simulation.rst`): no synchronization needed, threads = number of cores, manual distribution (mjData is larger than the cache).
6. **mjBatch pool** (`src/batch/batch.cc::Pool`): nthread including the caller, per-slice `alignas(64)` counters + stealing, park after a 50µs spin, wake only the workers needed.
7. **State row table + one mjData per thread** (`include/mujoco/mjbatch.h`): memory ∝ threads, bit-identical regardless of thread count.
8. **step continuation**: the mjSTAGE_VEL result for observation is reused by the next step's mj_step2 (persistent).
9. **Per-simulation error isolation**, **mjb_expand domain randomization**, **center-sample warm start**.
10. **RL setting reductions** (doc/mjx.rst): Newton 1 iteration, contact pair, maxhullvert≤64, triton GEMM 30%, TPU sparse+Newton 2~3x, GPU dense 10~20%.
- https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/src/batch/batch.cc
- https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/doc/programming/simulation.rst
