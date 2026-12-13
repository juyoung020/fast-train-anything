# shacklettbp/madrona — a GPU batch-simulation ECS engine

## Overview
A research game engine from Stanford (Shacklett et al., SIGGRAPH 2023). When an environment developer writes ECS systems (C++), the engine **compiles that source at run time with NVRTC into a single persistent megakernel**, and a device-side task-graph scheduler distributes work to warps and blocks per node (system). The same source also runs on a CPU thread-pool backend. Escape Room, Overcooked, Hide-and-Seek, the MJX batched renderer and more run on top of it.

## Speed claims
| Source | Content |
|---|---|
| README | "millions of aggregate simulation steps per second": numbers and conditions deferred to the paper (no numbers in the repository) |

## Techniques
### 1. Persistent megakernel + device task graph (persistent-megakernel-taskgraph)
- Bottleneck: launching dozens of small systems per step as separate kernels makes launch and synchronization cost dominate.
- Implementation: `megakernelImpl` receives (node, offset) with `TaskGraph::getWork` in the `while(true)` loop and executes it with `dispatch(func_id)` (a generated switch). A node's end is decided by an atomic counter decrement of `finishWork`, moving on to the next node with a global `cur_node_idx_`. When there is nothing to do, `__nanosleep(0)` spins.
- The number of invocations per node is fixed (fixedCount) or dynamic (numDynamicInvocations, computed by the preceding node): it runs only as many as there are live entities.
- Pitfall: all systems are in one kernel → the system with the largest register use determines occupancy.

### 2. Warp-aggregated atomics (warp-aggregated-atomics)
```cpp
if (lane_idx == 0)
    base_offset = cur_node->curOffset.fetch_add_relaxed(32 / num_threads_per_invocation);
base_offset = __shfl_sync(mwGPU::allActive, base_offset, 0);
```
If threads per invocation ≤ 32, one warp receives 32/k invocations with a single atomic operation. Above 32, at block level (thread 0 receives and shares via shared memory).

### 3. Deriving the register cap from the occupancy target (regcap-from-target-occupancy)
```cpp
uint32_t max_registers = 65536 / cfg.numThreads / cfg.numBlocksPerSM;
max_registers -= max_registers % 8;   // register allocation granularity 8
```
+ `__launch_bounds__(numThreads, numBlocksPerSM)`. Default 256 threads (`megakernel_consts.hpp`). Several (threads, blocks/SM) combinations are precompiled, and a **different megakernel per node** is chosen with JSON (`MADRONA_MWGPU_EXEC_CONFIG_FILE`) → heavy nodes get low occupancy and light nodes high occupancy. The SM count is also a `-DMADRONA_MWGPU_NUM_SMS` compile-time constant.

### 4. NVRTC + cache + LTO
- The `MADRONA_MWGPU_KERNEL_CACHE` path stores the init string + CUBIN, and the next run skips compilation.
- `-dlto` → nvJitLink `-lto` inlines device code of all translation units. Optimization options `-dopt=on --extra-device-vectorization`. The BVH raycast module is pinned with `-maxrregcount=96`.

### 5. Memory
- Archetype tables = per-component columns (SoA). Exported directly as tensors.
- Reserve a large virtual address range and add only physical pages with `mapMemory` (virtual-memory-reserve-grow) → no realloc or copy, stable pointers.
- The chunk allocator is a lock-free stack + a one-slot thread-local cache (`ChunkAllocator::allocChunk`).
- CUB OneSweep radix sort (8-bit, 4 passes) is adapted to run inside the megakernel and sort rows in world order (sort-by-world-for-locality).

### 6. CUDA graph
After building the megakernel launch nodes with `cuGraphAddKernelNode`, instantiate and replay every step.

## Use in training
- For environment steps with many small stages, "a persistent kernel + a device queue" beats "multiple launches". However, specify the register budget by working backward from the occupancy target.
- Distribute work for a dynamic number of entities with warp-aggregated atomics + shfl.

## Verification and measurement
- Device tracing (`MADRONA_TRACING`) records per-node block start and wait events.
- Debug the same code with the CPU backend.

## Anti-patterns
- A single megakernel configuration lets the heavy systems drag everything down → compensated by selecting a configuration per node.

## Sources
- https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/device/megakernel_impl.inl
- https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/device/taskgraph.cpp
- https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/cuda_exec.cpp
- https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/device/sort_archetype.cpp
- https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/device/state.cpp
- https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/device/include/madrona/memory.inl
