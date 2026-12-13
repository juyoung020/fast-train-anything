# iree-org/iree — MLIR end-to-end compiler and runtime

Commit `d7527a5cff72bee3e268349bf6a2d6a28a01e428`.

## Techniques
1. **Data tiling (mmt4d)** (`data-tiling-packed-layout`): operands are packed into a tile-contiguous layout, and the layout is propagated through the whole graph to eliminate repacking. Weights are packed once at compile time.
2. **NEON microkernel** (`register-blocked-microkernel`): `mmt4d_arm_64_base.c`:
```c
float32x4_t acc[16];                       // M0(≤8) × N0(8) / 4
rhs[i] = vld1q_f32(rhs_ptr + 4 * i);       // 2 of them
acc[0] = vfmaq_lane_f32(acc[0], rhs[0], vget_low_f32(lhs[0]), 0);
```
   Of 32 NEON registers, 16 accumulators + 2 rhs + 2 lhs. bf16/i8mm/dotprod/fp16fml are in separate files.
3. **Shared-memory padding** (`smem-row-padding`): `GPUReduceBankConflicts.cpp`.
4. **MMA schedule pruning** (`analytic-search-space-pruning`): candidates are filtered by shared memory (including multiple buffers), alignment and thread distribution.
5. **Concurrent stream regions** (`async-stream-partitioning`): independent regions are synchronized only with fences to reduce GPU idle.
6. **Avoiding shared atomics** (`avoid-shared-atomic-on-hot-path`): the idle mask is updated only at state transitions (removing 2N atomic RMWs per pump), with relaxed hints.
7. **Wake-up tree propagation** (`wake-tree-relay`): a woken worker wakes other workers in a chain.
8. **Topology placement** (`thread-affinity-pinning`): in units of cache-sharing groups.

## Use in training
CPU rollouts: rearrange weights once, minimize atomic updates of shared counters, and place workers per cache group. GPU: independent stages on separate streams.

## Verification
ukernel reference comparison tests and benchmarks.

## Sources
- https://github.com/iree-org/iree/blob/d7527a5cff72bee3e268349bf6a2d6a28a01e428/runtime/src/iree/builtins/ukernel/arch/arm_64/mmt4d_arm_64_base.c
- https://github.com/iree-org/iree/blob/d7527a5cff72bee3e268349bf6a2d6a28a01e428/runtime/src/iree/task/worker.c
- https://github.com/iree-org/iree/blob/d7527a5cff72bee3e268349bf6a2d6a28a01e428/compiler/src/iree/compiler/Codegen/Common/GPU/GPUHeuristics.cpp
- https://github.com/iree-org/iree/blob/d7527a5cff72bee3e268349bf6a2d6a28a01e428/compiler/src/iree/compiler/Codegen/Common/GPU/GPUReduceBankConflicts.cpp
- https://github.com/iree-org/iree/blob/d7527a5cff72bee3e268349bf6a2d6a28a01e428/compiler/src/iree/compiler/Dialect/Stream/Transforms/ScheduleConcurrency.cpp
