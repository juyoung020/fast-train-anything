# halide/Halide — algorithm/schedule separation DSL

Commit `5d95a5ab2fbb8187f44f2dc6d1a1a6b1a417d466`.

## Overview
Separates the computation definition (Func) from the schedule. Lowering passes automatically apply storage folding, sliding windows, loop-carried loads and asynchronous producers; the runtime thread pool is designed to reduce synchronization cost; the automatic schedulers (Adams2019 CPU, Anderson2021 GPU) use beam search with a neural-network cost model.

## Techniques
1. **Algorithm/schedule separation** (`algorithm-schedule-separation`): try different tiling, vectorization and parallelism with the same formula.
2. **Storage folding** (`storage-folding-ring-buffer`): `StorageFolding.cpp`: a buffer becomes a ring buffer of the consumer's window size. Register allocation is rounded up to a multiple of the vector width so register rotation is in vector units. The vectorized axis is not folded by default because of gather/scatter risk.
3. **Sliding window** (`sliding-window-recompute-elimination`): reuse values already computed in the serial loop, with a warm-up guard in consumer-first order.
4. **Loop-carried loads** (`loop-carried-load-reuse`): hand linearly shifting loads over to registers.
5. **Asynchronous producers** (`async-producer-semaphore-pipeline`): split the producer into a task, with semaphore synchronization.
6. **Spin then sleep** (`spin-then-sleep-worker-wait`): `thread_pool_common.h`:
```cpp
// Waking a thread costs tens of microseconds ...
constexpr int keep_awake_max_spins = 1 << 12;
for (int spin = 0; spin < 40 || (spin < keep_awake_max_spins && keep_awake_held()); spin++) {
    halide_thread_yield();  // return immediately when the atomic counter changes
```
7. **A/B team wake-up** (`targeted-wakeup-no-thundering-herd`): wake only as many as there are tasks, with semaphore waiters on a separate channel.
8. **Beam-search autoscheduler** (`learned-cost-model-beam-search`).

## Use in training
For CPU environment workers and preprocessing pipelines: cap the thread count (like HL_NUM_THREADS), cap spin waiting, and wake only the necessary number. Use ring buffers for frame stacks and n-step buffers.

## Verification
`test/correctness` (same result even when the schedule changes), `test/performance`.

## Anti-patterns
Unbounded spin → steals cores from other pools.

## Sources
- https://github.com/halide/Halide/blob/5d95a5ab2fbb8187f44f2dc6d1a1a6b1a417d466/src/runtime/thread_pool_common.h
- https://github.com/halide/Halide/blob/5d95a5ab2fbb8187f44f2dc6d1a1a6b1a417d466/src/StorageFolding.cpp
- https://github.com/halide/Halide/blob/5d95a5ab2fbb8187f44f2dc6d1a1a6b1a417d466/src/SlidingWindow.cpp
- https://github.com/halide/Halide/blob/5d95a5ab2fbb8187f44f2dc6d1a1a6b1a417d466/src/LoopCarry.cpp
- https://github.com/halide/Halide/blob/5d95a5ab2fbb8187f44f2dc6d1a1a6b1a417d466/src/AsyncProducers.cpp
- https://github.com/halide/Halide/blob/5d95a5ab2fbb8187f44f2dc6d1a1a6b1a417d466/src/autoschedulers/adams2019/AutoSchedule.cpp
