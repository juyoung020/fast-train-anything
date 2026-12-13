# Keep request state as ctypes struct arrays in shared memory read/written via from_buffer: no pickle or socket serialization, sockets only signal (`shm-struct-ipc-no-serialization`)

- Category: `thread-sync-reduction`
- Bottleneck: `preprocessing-cost`, `python-overhead`, `serialization`
- Repositories: 1

Also known as: Request state as a ctypes struct array in shared memory, read and written directly by processes via from_buffer - no pickle/socket serialization, sockets carry signals only

## Cases

### [ModelTC/LightLLM](../../analyses/ModelTC__LightLLM.md)

- Evidence: [lightllm/server/core/objs/shm_req_manager.py · ShmReqManager.init_to_req_objs](https://github.com/ModelTC/LightLLM/blob/9689562ef3489972ccc941f5aae38c241b546d07/lightllm/server/core/objs/shm_req_manager.py), [lightllm/server/core/objs/out_token_circlequeue.py · CircularQueue, QueueItem](https://github.com/ModelTC/LightLLM/blob/9689562ef3489972ccc941f5aae38c241b546d07/lightllm/server/core/objs/out_token_circlequeue.py)
- Use in training: When splitting env workers, learner and logger into processes, keep observation/reward arrays in shared-memory structs and send only indices through queues
- Pitfalls: Fixed-size fields, so token strings longer than LIGHTLLM_TOKEN_MAX_BYTES (1280) are truncated (warning)
- Pitfalls: Each request needs an atomic lock (AtomicLockItem) - a single-producer single-consumer ring queue needs no lock, only head/tail

```
self.reqs: List[Req] = (self.req_class * self.max_req_num).from_buffer(self.reqs_shm.buf)
...
class CircularQueue(ctypes.Structure):
    _fields_ = [("items", QueueItem * LIGHTLLM_OUT_TOKEN_QUEUE_SIZE), ("head", ctypes.c_int), ("tail", ctypes.c_int)]
```

