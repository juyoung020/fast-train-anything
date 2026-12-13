# Same-node ranks and workers share epoch/shard state and local cache via shared-memory arrays, scalars and barriers (no duplicate downloads) (`shm-cross-rank-state`)

- Category: `thread-sync-reduction`
- Bottleneck: `lock-contention`, `network-bandwidth`
- Repositories: 1

Also known as: Ranks and workers on the same node share epoch and shard state and the local cache via shared-memory arrays, scalars and barriers (removes duplicate downloads)

## Cases

### [mosaicml/streaming](../../analyses/mosaicml__streaming.md)

- Evidence: [streaming/base/shared/memory.py · SharedMemory](https://github.com/mosaicml/streaming/blob/1381ca1213fc95b6573efb44e5ec9f85c765ce1c/streaming/base/shared/memory.py), [streaming/base/dataset.py · SharedArray / SharedBarrier / SharedScalar (_next_epoch, cache filelock)](https://github.com/mosaicml/streaming/blob/1381ca1213fc95b6573efb44e5ec9f85c765ce1c/streaming/base/dataset.py)
- Use in training: When several GPU processes on a node use the same data, a single shared-memory cache means download and decoding happen only once
- Pitfalls: Downloads and deletions are protected by file locks - keep the locked section short

