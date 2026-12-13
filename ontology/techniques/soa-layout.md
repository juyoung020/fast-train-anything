# Per-field arrays, coalesced access (`soa-layout`)

- Category: `memory-layout`
- Bottleneck: `cache-miss`, `memory-bandwidth`, `uncoalesced-access`
- Repositories: 6

Also known as: A table per archetype, one column per component / Archetype Table - per-component contiguous column storage; SparseSet for frequently inserted/removed components / Coordinates as separate x/y/z component arrays (ld stride) / Last field axis is ENVS (env axis varies fastest); only arrays for cooperative kernels are env-first / Per-field state arrays + __restrict__ / Transposed SoA [DIM, n] inputs/outputs

## Cases

### [ECLIPSE-AI4Science/gradsolve](../../analyses/ECLIPSE-AI4Science__gradsolve.md)

- Evidence: [gradsolve/cuda/kernels/tsit5_template.cu.in · tsit5_kernel](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/kernels/tsit5_template.cu.in)
- Use in training: Lay out batched state buffers as [feature, env] so adjacent threads read contiguous addresses.
- Pitfalls: Host default is (n, dim), so transpose cost is separate

```
for (int i = 0; i < DIM; ++i) yloc[i] = y0[i * n + tid];   // transposed-SoA load
```

### [Genesis-Embodied-AI/Genesis](../../analyses/Genesis-Embodied-AI__Genesis.md)

- Evidence: [genesis/engine/solvers/rigid/data.py · jacobian: shape=(6, ENTITY_DOFS, ENVS)](https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/genesis/engine/solvers/rigid/data.py), [genesis/engine/solvers/rigid/data.py · RigidConfig.enable_constraint_env_first](https://github.com/Genesis-Embodied-AI/Genesis/blob/3b9ed9e6de41490a876c88776989b355aa645c10/genesis/engine/solvers/rigid/data.py)
- Use in training: If one thread is one env put the env axis innermost; if one block is one env put it outermost
- Pitfalls: thread=env kernels and block=env cooperative kernels want opposite layouts — chosen per array via a label (COOPERATIVE)

### [bevyengine/bevy](../../analyses/bevyengine__bevy.md)

- Evidence: [crates/bevy_ecs/src/storage/mod.rs · Tables / SparseSets](https://github.com/bevyengine/bevy/blob/3818d2003a0f3f1ac4b7ed188a60995cbccfcfcc/crates/bevy_ecs/src/storage/mod.rs)
- Use in training: Store large entity sims (swarms, multi-agent) as per-field contiguous arrays for cache, SIMD and GPU upload efficiency.
- Pitfalls: Adding/removing components moves entities between archetypes (row copy) - mark frequently changing ones as SparseSet

```
//!  - [`Tables`] - columnar contiguous blocks of memory, optimized for fast iteration.
//!  - [`SparseSets`] - sparse `HashMap`-like mappings from entities to components, optimized for random
//!    lookup and regular insertion/removal of components.
```

### [juyoung020/jsbsim-f16-cuda](../../analyses/juyoung020__jsbsim-f16-cuda.md)

- Evidence: [jsbsim_f16_cuda/fused_core.py · CORE_ARGS](https://github.com/juyoung020/jsbsim-f16-cuda/blob/1462017f6a5c724f9780c5d65b0c9552538ef426/jsbsim_f16_cuda/fused_core.py)
- Use in training: Keep batched sim state as per-field tensors and have the kernel read/write the same tensors in place so reset/observation code works unchanged.

```
REAL* __restrict__ pos, REAL* __restrict__ uvw, REAL* __restrict__ quat,
REAL* __restrict__ pqr, unsigned char* __restrict__ fresh, ...
```

### [samayala22/tinyvlm](../../analyses/samayala22__tinyvlm.md)

- Evidence: [vlm/backends/cuda/include/vlm_backend_cuda_kernels.cuh · collocs[0*collocs_ld + i], normals[k*normals_ld + i]](https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/vlm/backends/cuda/include/vlm_backend_cuda_kernels.cuh)
- Use in training: Keep entity state in per-component arrays so consecutive threads read consecutive addresses.

### [shacklettbp/madrona](../../analyses/shacklettbp__madrona.md)

- Evidence: [src/mw/device/state.cpp · StateManager::resizeArchetype](https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/device/state.cpp)
- Use in training: Expose the columns to be exported as observation tensors directly as PyTorch tensors (no copy)

