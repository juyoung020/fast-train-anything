# Block shuffle scattering shard samples only within block_size, limiting shards needed at once (cache lower bound) (`block-shuffle-cache-limit`)

- Category: `data-pipeline`
- Bottleneck: `dataloader-stall`, `memory-capacity`, `network-bandwidth`
- Repositories: 1

Also known as: A block shuffle that scatters shard samples only within a block_size range limits the number of shards needed at once (the cache lower bound)

## Cases

### [mosaicml/streaming](../../analyses/mosaicml__streaming.md)

- Evidence: [streaming/base/shuffle/py1e.py · block_size (1 << 18) Gaussian shift](https://github.com/mosaicml/streaming/blob/1381ca1213fc95b6573efb44e5ec9f85c765ce1c/streaming/base/shuffle/py1e.py), [streaming/base/dataset.py · cache_limit check (at least 4x the largest shard)](https://github.com/mosaicml/streaming/blob/1381ca1213fc95b6573efb44e5ec9f85c765ce1c/streaming/base/dataset.py)
- Use in training: When using a large dataset on a node with a small disk, tune cache size through the shuffle range
- Pitfalls: ValueError if cache_limit is below 4x the largest shard size - too low causes repeated download and deletion (thrashing)

