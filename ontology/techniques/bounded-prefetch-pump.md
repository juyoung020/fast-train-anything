# Dedicated dispatcher thread preloads at most N samples with semaphore (depth) backpressure, delivers FIFO, propagates exceptions through the queue (`bounded-prefetch-pump`)

- Category: `data-pipeline`
- Bottleneck: `dataloader-stall`, `gpu-idle`, `memory-capacity`
- Repositories: 1

Also known as: A dedicated dispatcher thread preloads at most N samples under semaphore (depth) backpressure, delivers them FIFO, and propagates exceptions through the queue

## Cases

### [NVIDIA/physicsnemo](../../analyses/NVIDIA__physicsnemo.md)

- Evidence: [physicsnemo/datapipes/io_pump.py · IOPump](https://github.com/NVIDIA/physicsnemo/blob/9e5d1e171a883940ba3cd512cabbf3abf559bac1/physicsnemo/datapipes/io_pump.py)
- Use in training: Fill I/O in the background while the main thread launches kernels so the GPU never waits for data
- Pitfalls: Single consumer only, dispatch_fn must not launch kernels (the main thread does the launching)

```
self._slots = threading.Semaphore(self._depth)
self._ready_queue: queue.Queue = queue.Queue()
# dispatch_fn is non-blocking and thread-safe, no device kernel launches
```

