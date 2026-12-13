# On task completion bump an event counter with atom.add.release and enqueue the next task only when counter+1 == triggers x iteration (`monotonic-event-counter-deps`)

- Category: `thread-sync-reduction`
- Bottleneck: `host-sync`, `launch-overhead`, `lock-contention`
- Repositories: 1

Also known as: On task completion raise an event counter with atom.add.release and enqueue the next task only when 'counter+1 == trigger count x iteration number' - counters are never reset, so no reset synchronization between iterations

## Cases

### [mirage-project/mirage](../../analyses/mirage-project__mirage.md)

- Evidence: [include/mirage/persistent_kernel/persistent_kernel.cuh · execute_worker (Trigger event)](https://github.com/mirage-project/mirage/blob/12b0502caffe35a97fbb54616843bc1b644a7aff/include/mirage/persistent_kernel/persistent_kernel.cuh)
- Use in training: When turning a GPU-resident multi-step loop into a persistent kernel, replace inter-stage barriers with a monotonic counter based on the iteration number
- Pitfalls: The counter is 64-bit - make sure iterations x triggers do not overflow
- Pitfalls: The consumer side must read with ld.acquire for the producer's writes to be visible

```
EventCounter count = atom_add_release_gpu_u64(&config.all_event_counters[event_index], 1);
int num_triggers = config.all_event_num_triggers[event_index];
if ((count + 1) == static_cast<EventCounter>(num_triggers) *
                   get_task_iteration_num(task_ids[queue_pos])) {
  // Refresh the event counter  (the reset code is commented out)
```

