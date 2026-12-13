# Split work into contiguous per-worker ranges (L2-friendly), 64-byte-aligned slots to remove false sharing, steal others' ranges in ring order when done (`cacheline-aligned-work-slots`)

- Category: `cpu-parallel`
- Bottleneck: `cache-miss`, `load-imbalance`, `lock-contention`
- Repositories: 1

Also known as: Split work into contiguous ranges per worker (L2-friendly), 64-byte-align slots to remove false sharing, then steal others' ranges in ring order when done

## Cases

### [google-deepmind/mujoco](../../analyses/google-deepmind__mujoco.md)

- Evidence: [src/engine/engine_thread.cc · WorkerSlot / RunTasks](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/src/engine/engine_thread.cc)
- Use in training: CPU vector-env worker pool with lock-free range distribution plus stealing
- Pitfalls: ndone_ and signal_ each alignas(64) too; omitting it causes false sharing between counters

```
struct alignas(64) WorkerSlot { std::atomic<int> cursor{0}; std::atomic<int> end{0}; };
static_assert(sizeof(WorkerSlot) == 64, "WorkerSlot must be one cache line");
WorkerSlot& slot = slots_[(threadId + d) % nworker];
int taskId = slot.cursor.fetch_add(1, std::memory_order_relaxed);
```

