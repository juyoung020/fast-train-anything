# Workers and scheduler poll the device-memory queue tail index with ld.acquire (`device-work-queue-polling`)

- Category: `thread-sync-reduction`
- Bottleneck: `load-imbalance`, `lock-contention`, `memory-bandwidth`
- Repositories: 1

Also known as: Workers and schedulers poll device-memory queue end indices with ld.acquire, reduce memory-system load with __nanosleep(10) when empty, and use a broadcast queue for bulk task events

## Cases

### [mirage-project/mirage](../../analyses/mirage-project__mirage.md)

- Evidence: [include/mirage/persistent_kernel/persistent_kernel.cuh · execute_worker / execute_scheduler (worker_queue_last_ready_task_id, sched_queues, get_rand_sched_id)](https://github.com/mirage-project/mirage/blob/12b0502caffe35a97fbb54616843bc1b644a7aff/include/mirage/persistent_kernel/persistent_kernel.cuh)
- Use in training: For task distribution inside a persistent kernel, use per-worker queues + acquire polling + a short nanosleep instead of a global lock
- Pitfalls: Two queues (local and remote, separating multi-GPU nvshmem events) per worker
- Pitfalls: Ordinary events are spread across random schedulers to prevent contention on one scheduler

```
last_event_pos[queue_idx] = ld_acquire_gpu_u64(&config.sched_queue_last_ready_event_id[sched_id]);
// nanosleep to avoid overwhelming I/O
__nanosleep(10);
use_bcast_queue = (event_desc.event_type == EVENT_LAUNCH_MASSIVE_TASKS || ...);
```

