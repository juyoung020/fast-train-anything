# mirage-project/mirage — superoptimizer + MPK megakernel

Commit `12b0502caffe35a97fbb54616843bc1b644a7aff` (default branch mpk).

## Speed claims
| Claim | Source | Condition |
|---|---|---|
| LLM inference latency reduced 1.2×~6.7× | README.md | not stated |

## Techniques
1. **Persistent megakernel** (`persistent-megakernel-taskgraph`): `persistent_kernel.cuh`: `__launch_bounds__(WORKER_NUM_THREADS,1)`, worker/scheduler split by blockIdx.
2. **Monotonic event counter** (`monotonic-event-counter-deps`):
```cpp
EventCounter count = atom_add_release_gpu_u64(&all_event_counters[idx], 1);
if ((count + 1) == num_triggers * iteration_num) { /* enqueue the next task */ }
```
   No reset → no reset synchronization needed between iterations.
3. **Device queue polling** (`device-work-queue-polling`): `ld_acquire_gpu_u64` + `__nanosleep(10)`, bulk work uses a broadcast queue and ordinary events a random scheduler.
4. **Fused superoptimization search** (`fusion-superoptimizer-search`): `src/search/`.

## Use in training
When turning a GPU-resident RL loop (environment step + policy inference) into a persistent kernel, use iteration-number-based counters for stage barriers and per-worker queues for work distribution.

## Anti-patterns
If the number of blocks is not a multiple of the number of workers, there is tail latency.

## Sources
- https://github.com/mirage-project/mirage/blob/12b0502caffe35a97fbb54616843bc1b644a7aff/include/mirage/persistent_kernel/persistent_kernel.cuh
- https://github.com/mirage-project/mirage/blob/12b0502caffe35a97fbb54616843bc1b644a7aff/README.md
- https://github.com/mirage-project/mirage/blob/12b0502caffe35a97fbb54616843bc1b644a7aff/src/search/search.cc
