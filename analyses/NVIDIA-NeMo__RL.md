# NVIDIA-NeMo/RL — NeMo RL

## Overview
The design documents (docs/design-docs/*) are very concrete. A distinguishing feature is the measurement system that splits an RL step into train, generation and refit and measures tokens/s/GPU for each.

## Speed claims
256 DGX-H100 GPUs, DeepSeek V3 GRPO on-policy: 21.6 tokens/s/GPU, step 75.6 s (one row of the performance-summary.md v0.8 table).

## Techniques
- **shard-to-shard refit**: the default non-colocated path broadcasts full tensors → nccl_reshard sends only the required bytes from training shards to generation shards. For quantized sources, logical BF16 is transmitted and FP8 quantization happens on the receiving side. NRL_REFIT_NUM_STREAMS=2 overlaps reshard per PP stage.
- **PPO streaming**: for each chunk of completed groups, value fwd → policy/ref fwd → GAE → policy bwd, with the step taken once at the end. The policy gradient stays GPU-resident, and only parameters and optimizer state are offloaded. Per-chunk advantage normalization is forbidden.
- **Tail-aware chunk selection**: 128 batch, minimum 32 → 88+40 instead of 88+32+8.
- **CP load balancing**: pad sequences to multiples of cp·2·tp and pair front and back pieces (balances the causal triangle).
- **Sorted + strided dynamic batching**: sort within a chunk, distribute with [i::shards], and pad each micro-batch only to its own maximum length.

## Measurement
Per-phase tokens/s/GPU, step time breakdown, MFU, recipe YAML pinned.

## Sources
- https://github.com/NVIDIA-NeMo/RL/blob/8f1d9b8179da91c51474bf3703279e8e7821e5eb/docs/about/performance-summary.md
- https://github.com/NVIDIA-NeMo/RL/blob/8f1d9b8179da91c51474bf3703279e8e7821e5eb/docs/design-docs/nccl-reshard-refit.md
- https://github.com/NVIDIA-NeMo/RL/blob/8f1d9b8179da91c51474bf3703279e8e7821e5eb/docs/design-docs/ppo-colocated-streaming.md
- https://github.com/NVIDIA-NeMo/RL/blob/8f1d9b8179da91c51474bf3703279e8e7821e5eb/docs/design-docs/sequence-packing-and-dynamic-batching.md
