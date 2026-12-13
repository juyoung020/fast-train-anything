# meta-pytorch/torchsnapshot analysis

Commit 271ba4ee23217ad3a9a3afb67aca073ee2eba26c · relevance partial

## Overview
Reducing the cost of distributed checkpointing (post-processing).

## Techniques (from the viewpoint of reducing post-processing)
- **Asynchronous staging pipeline (async-checkpoint-writer)**: D2H staging and writes overlapped with asyncio; per-rank memory budget = available memory x factor / number of local ranks.
- **Replicated-write distribution (replicated-tensor-dedup-save)**: assignment to the least-loaded rank.
- **Chunks and slabs (chunk-and-slab-io)**: 512MB chunks, 128MB slabs, I/O concurrency of 16 per rank.
- **Zero-copy serialization (zero-copy-serialization)**.

## Sources
- https://github.com/meta-pytorch/torchsnapshot/blob/271ba4ee23217ad3a9a3afb67aca073ee2eba26c/torchsnapshot/scheduler.py
- https://github.com/meta-pytorch/torchsnapshot/blob/271ba4ee23217ad3a9a3afb67aca073ee2eba26c/torchsnapshot/partitioner.py
- https://github.com/meta-pytorch/torchsnapshot/blob/271ba4ee23217ad3a9a3afb67aca073ee2eba26c/torchsnapshot/knobs.py
