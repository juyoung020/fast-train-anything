# Choose thread or process for parallel transforms; threads when ops release the GIL (decoding, torch) or on free-threaded Python, avoiding serialization (`thread-or-process-mapper`)

- Category: `thread-sync-reduction`
- Bottleneck: `preprocessing-cost`, `python-overhead`, `serialization`
- Repositories: 1

Also known as: Choose thread/process for transform-function parallelism - for GIL-releasing ops (decoding, torch) or free-threaded Python, threads remove serialization cost

## Cases

### [meta-pytorch/data](../../analyses/meta-pytorch__data.md)

- Evidence: [torchdata/nodes/map.py · _ParallelMapperIter (method Literal thread/process)](https://github.com/meta-pytorch/data/blob/a0266d0646083cad2a2e7ed101f3a0ec4d4c53a9/torchdata/nodes/map.py)
- Use in training: If observation decoding and augmentation are GIL-releasing ops like numpy/torch, remove pickle cost with thread workers instead of processes
- Pitfalls: Pure-Python ops do not speed up with threads because of the GIL (choose processes)

```
self._in_q = queue.Queue() if method == "thread" else mp_context.Queue()
self._max_tasks = 2 * self.num_workers if max_concurrent is None else max_concurrent
self._sem = threading.BoundedSemaphore(value=self._max_tasks)
```

