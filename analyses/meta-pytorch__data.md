# meta-pytorch/data (torchdata nodes) analysis

Commit a0266d0646083cad2a2e7ed101f3a0ec4d4c53a9 · relevance partial

## Overview
Replaces DataLoader with composable nodes (Mapper, Batcher, PinMemory, Prefetcher, Loader).

## Techniques (from the viewpoint of reducing threads and synchronization)
- **thread/process choice (thread-or-process-mapper)**: threads if the operation releases the GIL or Python is free-threaded → zero pickle.
- **Semaphore bound (bounded-inflight-semaphore)**: default 2 x workers.
- **Unordered output (unordered-output-option)**: in_order=False removes tail latency. If True, `_sort_worker` restores order with a dict buffer.
- **Single pin thread on 1 core (pin-memory-single-thread)**: `torch.set_num_threads(1)`.
- **Resume state (checkpointable-loader-state)**: node snapshots.

## Sources
- https://github.com/meta-pytorch/data/blob/a0266d0646083cad2a2e7ed101f3a0ec4d4c53a9/torchdata/nodes/map.py
- https://github.com/meta-pytorch/data/blob/a0266d0646083cad2a2e7ed101f3a0ec4d4c53a9/torchdata/nodes/pin_memory.py
