# mosaicml/streaming analysis

Commit 1381ca1213fc95b6573efb44e5ec9f85c765ce1c · relevance partial

## Overview
A streaming dataset from remote object storage (MDS shards). The core is **elastic determinism**: the same sample order and mid-epoch resume even when the number of nodes changes.

## Techniques
- **Canonical-node deterministic shuffle (elastic-deterministic-shuffle)**: `py1e.py`: the shard order is fixed by the run seed, split at canonical node boundaries, and only the order within a node is shuffled with the epoch seed.
- **Block shuffle and cache limit (block-shuffle-cache-limit)**: Gaussian shift within a range of block_size (2^18), cache_limit ≥ the largest shard x4.
- **predownload (async-prefetch-overlap)**: default 8 x batch.
- **Shared-memory state (shm-cross-rank-state)**: ranks on a node share state with SharedArray/Barrier/Scalar, removing duplicate downloads.

## Use in training
Reproducibility of spot-instance resume and sharing of the data cache within a node.

## Sources
- https://github.com/mosaicml/streaming/blob/1381ca1213fc95b6573efb44e5ec9f85c765ce1c/streaming/base/shuffle/py1e.py
- https://github.com/mosaicml/streaming/blob/1381ca1213fc95b6573efb44e5ec9f85c765ce1c/streaming/base/partition/orig.py
- https://github.com/mosaicml/streaming/blob/1381ca1213fc95b6573efb44e5ec9f85c765ce1c/streaming/base/dataset.py
