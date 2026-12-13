# huggingface/accelerate

## Overview
A common wrapper for distributed and mixed-precision training. No kernels. The speed-related parts are training-loop-level hooks for skipping communication, supplying data and offloading.

## Speed claims
No quantitative speed claims.

## Techniques
- **Skipping all-reduce during accumulation**: `_do_sync` decides with `step % num_steps` whether to synchronize, DDP `no_sync`/FSDP2 `set_requires_gradient_sync(False)`. [accelerator.py](https://github.com/huggingface/accelerate/blob/bcc1fe6c8a53945effd3987caf6ee2069148ae84/src/accelerate/accelerator.py)
- **One-batch lookahead + non_blocking H2D**: DataLoaderShard. [data_loader.py](https://github.com/huggingface/accelerate/blob/bcc1fe6c8a53945effd3987caf6ee2069148ae84/src/accelerate/data_loader.py)
- **rank0 dispatch**: rank0 reads, announces the structure with broadcast_object_list, and broadcasts tensors. For data that cannot be sharded.
- **Per-layer weight offload hook**: AlignDevicesHook loads just before forward and moves back to meta right after. [hooks.py](https://github.com/huggingface/accelerate/blob/bcc1fe6c8a53945effd3987caf6ee2069148ae84/src/accelerate/hooks.py)

## Verification
Repository tests focus on correctness; no performance benchmarks.

## Anti-patterns
- The dispatcher is a rank0 bottleneck + a pickle broadcast per batch (host synchronization).
- AlignDevicesHook uses synchronous copies, so on a training hot path the GPU waits for PCIe.

## Sources
- https://github.com/huggingface/accelerate/blob/bcc1fe6c8a53945effd3987caf6ee2069148ae84/src/accelerate/accelerator.py
- https://github.com/huggingface/accelerate/blob/bcc1fe6c8a53945effd3987caf6ee2069148ae84/src/accelerate/data_loader.py
- https://github.com/huggingface/accelerate/blob/bcc1fe6c8a53945effd3987caf6ee2069148ae84/src/accelerate/hooks.py
