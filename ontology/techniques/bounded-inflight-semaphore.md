# Cap in-flight tasks with a semaphore (default 2x workers) to prevent memory blowup and queue waits (`bounded-inflight-semaphore`)

- Category: `thread-sync-reduction`
- Bottleneck: `memory-capacity`, `thread-oversubscription`
- Repositories: 1

Also known as: Cap the number of in-flight tasks with a semaphore (default 2x workers) - prevents memory blowup and queue waiting

## Cases

### [meta-pytorch/data](../../analyses/meta-pytorch__data.md)

- Evidence: [torchdata/nodes/map.py · BoundedSemaphore(_max_tasks)](https://github.com/meta-pytorch/data/blob/a0266d0646083cad2a2e7ed101f3a0ec4d4c53a9/torchdata/nodes/map.py), [torchdata/nodes/pin_memory.py · _pin_memory_loop(semaphore)](https://github.com/meta-pytorch/data/blob/a0266d0646083cad2a2e7ed101f3a0ec4d4c53a9/torchdata/nodes/pin_memory.py)
- Use in training: Bound the number of async env-step and data tasks issued to stabilize memory and latency

