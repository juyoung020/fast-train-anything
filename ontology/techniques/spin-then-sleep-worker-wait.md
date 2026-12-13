# Idle workers poll an atomic counter 40 times (up to 4096 on keep-alive) before sleeping on a condvar, removing wakeup cost between parallel fors (`spin-then-sleep-worker-wait`)

- Category: `thread-sync-reduction`
- Bottleneck: `latency-bound`, `launch-overhead`, `lock-contention`, `thread-oversubscription`
- Repositories: 4

Also known as: An idle worker does SpinPause a microsecond-calibrated number of times and then tries to steal, and blocks in the OS if nothing is found (options to turn off spinning and cap backoff) / Idle threads poll an atomic state variable for 50ms and only then sleep on a condition variable / Idle workers poll an atomic counter 40 times (up to 4096 when keep-awake is requested) before sleeping on a condvar, removing wake cost between parallel-fors / Switch shared-memory bus polling to a 50us sleep only after 256 yields

## Cases

### [halide/Halide](../../analyses/halide__Halide.md)

- Evidence: [src/runtime/thread_pool_common.h · halide_cond_with_spinning::wait / keep_awake_max_spins](https://github.com/halide/Halide/blob/5d95a5ab2fbb8187f44f2dc6d1a1a6b1a417d466/src/runtime/thread_pool_common.h)
- Use in training: When a CPU env worker pool opens a parallel-for every step, short spin-waits remove wake latency; lower the spin cap when competing for cores with other pools
- Pitfalls: Unbounded spinning steals cores from other thread pools (PyTorch, OpenMP); a cap is needed
- Pitfalls: Mutex is released while spinning (unlock → poll → lock)

```
// Waking a thread costs tens of microseconds, so
// once a thread has been idle for a few milliseconds, spinning any longer saves
// at most about 1% of the idle time.
constexpr int keep_awake_max_spins = 1 << 12;
for (int spin = 0;
     spin < 40 || (spin < keep_awake_max_spins && keep_awake_held()); spin++) {
    halide_thread_yield();
```

### [kvcache-ai/ktransformers](../../analyses/kvcache-ai__ktransformers.md)

- Evidence: [kt-kernel/cpu_backend/worker_pool.cpp · InNumaPool::worker_thread](https://github.com/kvcache-ai/ktransformers/blob/48c983a37f7896a4f1956c0f6a2bc5963b32232f/kt-kernel/cpu_backend/worker_pool.cpp)
- Use in training: Loops that repeat short per-layer CPU tasks should spin briefly instead of sleeping threads to remove wakeup latency (tens of us)
- Pitfalls: Spinning burns a core, contending with hyperthread siblings and other processes

```
} else if (status == ThreadStatus::WAITING) {
  auto duration = ...(now - start).count();
  if (duration > 50) {
    std::unique_lock<std::mutex> lock(thread_state_[thread_id].mutex);
    thread_state_[thread_id].cv.wait(lock, [&] { return ...status != ThreadStatus::WAITING; });
```

### [microsoft/onnxruntime](../../analyses/microsoft__onnxruntime.md)

- Evidence: [include/onnxruntime/core/platform/EigenNonBlockingThreadPool.h · ThreadPoolTempl::ComputeSpinCount / ScaleSpinCountForBackoff / EnableSpinning / DisableSpinning](https://github.com/microsoft/onnxruntime/blob/f10bb94f27576067e79483470d63ffd8eaabc1df/include/onnxruntime/core/platform/EigenNonBlockingThreadPool.h)
- Use in training: When using ORT inference inside a PyTorch training process, turn off ORT spinning and reduce the intra-op thread count to prevent oversubscription
- Pitfalls: The default spin is long (about 1M iterations), stealing cores when used in the same process as other frameworks - turn spinning off with a session option (allow_spinning=0)

```
if (spin_duration_us < 0) return 1 << 20;  // ~1M iterations (original default)
int ns_per_iter = CalibrateSpinPauseNs();
auto count = static_cast<int64_t>(spin_duration_us) * 1000 / ns_per_iter;
steal_interval_(std::max(spin_count_ / 100, 1)),
```

### [onurtuncer/Hemerion](../../analyses/onurtuncer__Hemerion.md)

- Evidence: [sim/i2c_shm/src/i2c_shm_link.cpp · backoff (kSpinsBeforeSleep = 256, kBackoff = 50us)](https://github.com/onurtuncer/Hemerion/blob/685657d1e344ad1faaec7d096f73c2005fb40961/sim/i2c_shm/src/i2c_shm_link.cpp)
- Use in training: In shared-memory handoffs between CPU environment workers and the learner where responses take microseconds, spin briefly and then sleep - removing lock and condition-variable round-trip latency and avoiding wasted cores when idle.
- Pitfalls: On Windows sleep is in scheduler-tick (15.6 ms) units, so the 50us backoff stretches to one tick (pacing.hpp comment).
- Pitfalls: Inferred - if more processes than cores spin, the yield sections steal CPU from each other.

```
if (spins < kSpinsBeforeSleep) { ++spins; std::this_thread::yield(); return; }
std::this_thread::sleep_for(kBackoff);
```

