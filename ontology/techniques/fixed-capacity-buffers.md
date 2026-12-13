# Preallocation + atomic append + overflow flag (`fixed-capacity-buffers`)

- Category: `memory-layout`
- Bottleneck: `communication`, `correctness-risk`, `launch-overhead`, `memory-bandwidth`, `memory-capacity`, `memory-roundtrip`, `recompilation`
- Repositories: 16

Also known as: Allocate cell/neighbor lists at max occupancy×capacity_multiplier (default 1.25); overflow signaled by did_buffer_overflow bit and the host reallocates / Allocate scratch vectors and history matrices once in the constructor / Cache step output and batched ray query buffers per entity to remove per-step heap allocation / Error when the scattering-point LUT capacity is exceeded (no silent truncation) / Fixed-size traffic container; when full, replace the farthest/lowest-alarm target / In-place RHS pde_odes!(dudt,u,p,t) + @inbounds inner loops / Keep carry h and a_prod in VMEM scratch, blockwise fori_loop, fp32 accumulation, halve block size until it divides evenly / Keep per-env agent state/unroll in learner-side fixed-size Aggregator/UnrollStore, reset via index where / Preallocate arrays/dicts to the number of supports during transcription (sizehint!, undef arrays, @inbounds) / Preallocate nconmax/njmax + append to an all-world shared contact pool via atomic_add + overflow check / Preallocate solver working memory as a cache object reused across repeated calls / Preallocate the KV cache at max length and manage it with a length tensor, advancing only accepted-token KV with copy_ / Precompute per-step wake size (min(step, max_wake_rows) x span panels) and preallocate all step arrays before run / Preserve scratch and invalidate with a valid flag instead of reallocating buffers per frame / Static input buffers for the graph + padding to the max object count per context key / Statically allocated fixed-capacity object pools and queue registry (no heap, nullptr and error code when full)

## Cases

### [PatWie/CppNumericalSolvers](../../analyses/PatWie__CppNumericalSolvers.md)

- Evidence: [include/cppoptlib/solver/lbfgs.h · x_diff_memory_ / grad_diff_memory_ / scratch buffers](https://github.com/PatWie/CppNumericalSolvers/blob/a675d14e43492a409bdd4df9621915f86afcbccd/include/cppoptlib/solver/lbfgs.h)
- Effect: claim: On small problems (2-50 dimensions), per-iteration allocation is ~10% of the total; source: include/cppoptlib/solver/lbfgs.h; conditions: trigonometric-10D
- Use in training: In hot loops with small state, removing dynamic allocation takes a noticeable share (10%).

```
// Scratch buffers used every outer iteration.  Pre-sizing them
// once here avoids a malloc/free pair per OptimizationStep call.
// ... at small problem sizes (2-50 D) those per-iteration allocations accounted for ~10
// percent of total run time on the trigonometric-10D benchmark.
```

### [SafeAILab/EAGLE](../../analyses/SafeAILab__EAGLE.md)

- Evidence: [eagle/model/kv_cache.py · KVCache.cat, initialize_past_key_values](https://github.com/SafeAILab/EAGLE/blob/cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b/eagle/model/kv_cache.py)
- Use in training: Preallocation + in-place copy instead of dynamic cat

```
dst.copy_(tgt, non_blocking=True)
```

### [SciML/FiniteVolumeMethod1D.jl](../../analyses/SciML__FiniteVolumeMethod1D.jl.md)

- Evidence: [src/equations.jl · pde_odes!](https://github.com/SciML/FiniteVolumeMethod1D.jl/blob/a6e46229a6f9263e4bb2fe26836c2d5106d45ec3/src/equations.jl)
- Use in training: Write the step function in place into the output buffer and remove bounds checks.
- Pitfalls: Evaluates diffusion coefficient D 3 times per node (neighbors duplicate) - switching to a face-based loop cuts it to 1/3 (inferred)

```
@inbounds for i in (firstindex(dudt) + 1):(lastindex(dudt) - 1)
    ...
    dudt[i] = inv(Vᵢ) * (D̄ᵢᵢ₊₁ * ((u[i + 1] - u[i]) / hᵢ) - D̄ᵢ₋₁ᵢ * ((u[i] - u[i - 1]) / hᵢ₋₁)) + Rᵢ
```

### [alphaville/optimization-engine](../../analyses/alphaville__optimization-engine.md)

- Evidence: [rust/src/core/panoc/panoc_cache.rs · PANOCCache](https://github.com/alphaville/optimization-engine/blob/e243d0992ba0b091287199ed8b4d3bc9a63fcf35/rust/src/core/panoc/panoc_cache.rs), [rust/src/alm/alm_cache.rs · AlmCache](https://github.com/alphaville/optimization-engine/blob/e243d0992ba0b091287199ed8b4d3bc9a63fcf35/rust/src/alm/alm_cache.rs)
- Use in training: When solving MPC every control period, reuse the cache for zero allocation and warm-start from the previous solution.

### [anomalyco/rune](../../analyses/anomalyco__rune.md)

- Evidence: [changelog/unreleased/2026-12-06-perf-5j-rune-alloc-reuse.md · Presented valid: bool flag](https://github.com/anomalyco/rune/blob/4262ca1a28ff4dc247810d8b9ba00a9789755459/changelog/unreleased/2026-12-06-perf-5j-rune-alloc-reuse.md)
- Use in training: Keep rollout buffers instead of recreating them per episode and invalidate with a valid mask.
- Pitfalls: When a large window shrinks, the oversized storage must be shrunk (docs confirm via tests).

### [camUrban/PteraSoftware](../../analyses/camUrban__PteraSoftware.md)

- Evidence: [pterasoftware/_unsteady_ring_vortex_lattice_method.py · Pre-allocate the per step wake stacks (wake_sizes_per_step)](https://github.com/camUrban/PteraSoftware/blob/1c7b09f84910baf851b4d4d471c71c6f7be6f5e0/pterasoftware/_unsteady_ring_vortex_lattice_method.py)
- Use in training: Preallocate variable-length state (trajectories, wakes) at max size.
- Pitfalls: All steps are kept, so memory scales with step count (benchmarks measure memory separately)

### [gazebosim/gz-sim](../../analyses/gazebosim__gz-sim.md)

- Evidence: [src/systems/physics/Physics.cc · batchRayCache (BatchRayCacheEntry) / stepOutput{std::in_place}](https://github.com/gazebosim/gz-sim/blob/b24cfeade5084df4712d5e232678784c17a39706/src/systems/physics/Physics.cc)
- Use in training: Reuse raycast sensor queries and output vectors (clear then refill, keep capacity)

```
/// \brief Per-entity cached batch ray query buffers to avoid per-step
/// heap allocation. Input is cleared and refilled each step; output retains
/// its allocated capacity so the physics engine can reuse it.
```

### [google-deepmind/mujoco_warp](../../analyses/google-deepmind__mujoco_warp.md)

- Evidence: [mujoco_warp/_src/collision_driver.py · _add_geom_pair (cid = wp.atomic_add(ncollision_out, 0, 1))](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/collision_driver.py), [mujoco_warp/_src/forward.py · _check_overflow_builder](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/forward.py)
- Use in training: Dynamic contacts in static memory, overflow reported as a metric
- Pitfalls: Excess contacts are silently dropped; tune with --measure_alloc, overflow_behavior=error

### [google-deepmind/recurrentgemma](../../analyses/google-deepmind__recurrentgemma.md)

- Evidence: [recurrentgemma/jax/pallas.py · linear_rnn_pallas_kernel, compute_tile_size, get_acc_dtype](https://github.com/google-deepmind/recurrentgemma/blob/2efa84dac0e68e63547a27a18fa943c98f1c312e/recurrentgemma/jax/pallas.py)
- Use in training: Scan kernel tile selection

### [google-research/seed_rl](../../analyses/google-research__seed_rl.md)

- Evidence: [agents/vtrace/learner.py · UnrollStore, Aggregator.reset(envs_needing_reset)](https://github.com/google-research/seed_rl/blob/0e1e0ac9178a670ad1e1463baed92020e88905ec/agents/vtrace/learner.py)
- Use in training: No round-tripping RNN state to actors

### [infiniteopt/InfiniteOpt.jl](../../analyses/infiniteopt__InfiniteOpt.jl.md)

- Evidence: [src/TranscriptionOpt/transcribe.jl · _transcribe_infinite_variable (sizehint!(Dict...), @inbounds vrefs[var_idx...])](https://github.com/infiniteopt/InfiniteOpt.jl/blob/127d68e7384cced3791371d5c44662a9b806eba8/src/TranscriptionOpt/transcribe.jl)
- Use in training: Avoid container reallocation when building large discretized problems.

### [jax-md/jax-md](../../analyses/jax-md__jax-md.md)

- Evidence: [jax_md/partition.py · neighbor_list (capacity_multiplier=1.25)](https://github.com/jax-md/jax-md/blob/a279379b55110a9a9cb29957b9775ad7da8dbe90/jax_md/partition.py), [jax_md/partition.py · neighbor_fn (max_occupancy = int(occupancy * capacity_multiplier + _extra_capacity))](https://github.com/jax-md/jax-md/blob/a279379b55110a9a9cb29957b9775ad7da8dbe90/jax_md/partition.py)
- Use in training: Standard pattern for handling interactions with varying counts (contacts·neighbors) at static size inside jit
- Pitfalls: Overflow must be checked on host, so check per chunk outside lax.scan (doc example pattern)
- Pitfalls: Reallocation changes shape, triggering jit recompile

```
max_occupancy = int(occupancy * capacity_multiplier + _extra_capacity)
err = err.update(PEC.CELL_LIST_OVERFLOW, cl.did_buffer_overflow)
# user loop: if nbrs.did_buffer_overflow: nbrs = neighbor_fn.allocate(R)  (recompile)
```

### [lyusupov/SoftRF](../../analyses/lyusupov__SoftRF.md)

- Evidence: [software/firmware/source/SoftRF/src/TrafficHelper.cpp · AddTraffic (max_dist_ndx, min_level_ndx)](https://github.com/lyusupov/SoftRF/blob/06a2eb359f812595bba3ca169b8aa719c38917d3/software/firmware/source/SoftRF/src/TrafficHelper.cpp)
- Use in training: Keep multi-entity observations (nearest N) in fixed slots replaced by priority (distance, threat) so observation size is fixed and batching is easy

### [meco-group/campd](../../analyses/meco-group__campd.md)

- Evidence: [src/campd/training/base.py · CUDAGraphCfg.context_buffer_sizes / _TrainCUDAGraphManager._ensure_context_buffer](https://github.com/meco-group/campd/blob/ad0a3228791842e5d0dcb38d8fbfac78ff095e20/src/campd/training/base.py), [src/campd/training/base.py · _TrainCUDAGraphManager.copy_batch](https://github.com/meco-group/campd/blob/ad0a3228791842e5d0dcb38d8fbfac78ff095e20/src/campd/training/base.py)
- Use in training: Copy variable-length set observations (enemy count, obstacle count) with copy_ into static buffers padded to the max count so graph replay is possible.
- Pitfalls: Variable-count obstacles must be padded to the max so graph addresses and shapes are fixed

```
# Context buffer sizes: mapping from context key to max number of objects
# e.g. {"spheres": 10, "cuboids": 5}
self.traj_buffer.copy_(batch.trajectory, non_blocking=True)
self._graph_stream.wait_stream(torch.cuda.current_stream(self.device))
```

### [onurtuncer/Hemerion](../../analyses/onurtuncer__Hemerion.md)

- Evidence: [modules/rtos_core/include/hemerion/rtos_core/memory_pool.h · MemoryPool<T, Capacity>](https://github.com/onurtuncer/Hemerion/blob/685657d1e344ad1faaec7d096f73c2005fb40961/modules/rtos_core/include/hemerion/rtos_core/memory_pool.h), [modules/rtos_core/src/queue_registry.cpp · QueueRegistry::register_queue (kRegistryFull)](https://github.com/onurtuncer/Hemerion/blob/685657d1e344ad1faaec7d096f73c2005fb40961/modules/rtos_core/src/queue_registry.cpp)
- Use in training: Remove dynamic allocation in real-time loops.

### [radarsimx/radarsimpy](../../analyses/radarsimx__radarsimpy.md)

- Evidence: [CHANGELOG.md · [ERROR_PO_LUT_OVERFLOW]](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/CHANGELOG.md)
- Use in training: Make fixed-capacity buffer overflow an explicit error instead of silently missing results

