# ByteDance-Seed/ByteCheckpoint — checkpointing that does not stop training

## Overview
Public implementation of the NSDI 2025 paper (arXiv 2407.20143). One `bcp.save/load(path, {"model","optimizer","extra_state"}, framework="fsdp")` handles DDP, FSDP and FSDP2, and automatically reshards to a new parallel configuration at load time.

## Speed claims
| Item | Value |
|---|---|
| Training stall time | 54.20x reduction on average |
| Save / load time | up to 9.96x / 8.80x |
(versus open-source checkpoint systems, from the paper abstract)

## Techniques
- **Pinned memory pool** (`engine/memory_pool.py`): takes from per-size sets and returns them. A new buffer is created with `share_memory_()` followed by `cudaHostRegister`.
- **Asynchronous write** (`engine/store_engine.py`): training resumes once D2H finishes; the file write is a Future.
- **Size-balanced buckets** (`_split_by_size_and_type`): largest tensors first, into the least-full bucket.
- **Replicated tensor deduplication + plan cache** (`planner/default_planner.py`).
- **Resharding at load**: demo of saving on 8 GPUs and resuming on 4 GPUs.

## Use in training
Even with a short checkpoint interval in long training, the stall time is on the order of D2H. In RL, a training checkpoint can be loaded directly into a different parallel configuration.

## Anti-patterns
- Freeing a pinned buffer at the wrong time causes CUDA error 712.

## Sources
- https://github.com/ByteDance-Seed/ByteCheckpoint/blob/6f00167c153f3e65a67240aaa5ef4850a1c740fd/bytecheckpoint/engine/memory_pool.py
- https://github.com/ByteDance-Seed/ByteCheckpoint/blob/6f00167c153f3e65a67240aaa5ef4850a1c740fd/bytecheckpoint/engine/store_engine.py
- https://arxiv.org/abs/2407.20143
