# webdataset/webdataset analysis

Commit e0953f9bba17b416d5792d5a263b171c266e78be · relevance partial

## Overview
tar shards + IterableDataset. The core is replacing random access (opening millions of small files) with sequential streaming.

## Techniques
- **Sequential shard I/O (sharded-sequential-io)**: `split_by_node`/`split_by_worker` distribute shards with `islice(src, rank, None, world)`. Infinite stream with resampled.
- **Streaming shuffle buffer (streaming-shuffle-buffer)**: `filters.py::_shuffle`: buffer bufsize, output starts once only initial is filled, filling two at a time.
- **Aligned binary tensors (aligned-binary-tensor-format)**: tenbin, chunks in multiples of 64B, used directly with mmap and RDMA.

## Anti-patterns
Shuffling without a seed → not reproducible.

## Sources
- https://github.com/webdataset/webdataset/blob/e0953f9bba17b416d5792d5a263b171c266e78be/src/webdataset/filters.py
- https://github.com/webdataset/webdataset/blob/e0953f9bba17b416d5792d5a263b171c266e78be/src/webdataset/shardlists.py
- https://github.com/webdataset/webdataset/blob/e0953f9bba17b416d5792d5a263b171c266e78be/src/webdataset/tenbin.py
