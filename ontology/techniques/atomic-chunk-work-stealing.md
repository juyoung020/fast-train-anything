# Dedicated mjBatch pool with nthread workers including the caller (`atomic-chunk-work-stealing`)

- Category: `thread-sync-reduction`
- Bottleneck: `load-imbalance`, `lock-contention`, `thread-oversubscription`
- Repositories: 2

Also known as: Dedicated mjBatch pool; nthread includes the caller, per-slice alignas(64) atomic counters plus stealing other slices, park after 50µs spin, wake only needed workers (if sims < threads the rest stay parked) / Dynamic distribution (work stealing) grabbing task indices in chunks via atomic fetch_add(block), with pre/post callbacks

## Cases

### [google-deepmind/mujoco](../../analyses/google-deepmind__mujoco.md)

- Evidence: [src/batch/batch.cc · class Pool / Pool::Work / struct alignas(64) Counter](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/src/batch/batch.cc)
- Use in training: Hide wake latency between consecutive step calls with short spins; small batches wake only the threads they need.
- Pitfalls: long spins compete for CPU with other work; keep it short at 50µs

```
// thread pool of nthread - 1 workers and the caller, which is thread nthread - 1
// wake the parked workers only if the call needs one of them: a call on fewer
// simulations than threads leaves the others parked
static constexpr std::chrono::microseconds kSpin{50};  // spin this long before parking
```

### [kvcache-ai/ktransformers](../../analyses/kvcache-ai__ktransformers.md)

- Evidence: [kt-kernel/cpu_backend/worker_pool.cpp · InNumaPool::do_work_stealing_job_async, process_tasks](https://github.com/kvcache-ai/ktransformers/blob/48c983a37f7896a4f1956c0f6a2bc5963b32232f/kt-kernel/cpu_backend/worker_pool.cpp)
- Use in training: For CPU work with uneven load (different token counts per expert), distribute dynamically with an atomic counter instead of static partitioning
- Pitfalls: Small block size causes atomic contention; large causes imbalance

```
int task_id = curr_.fetch_add(block, std::memory_order_acq_rel);
```

