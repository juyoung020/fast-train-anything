# facebookresearch/xformers analysis

## Overview
Transformer building blocks. Today the core is dispatchers wrapping FA/CUTLASS/CK rather than its own kernels, and sequence-parallel fused operations. Commit read `25217ff`.

## Techniques
1. **Backend-priority dispatch** (`ops/fmha/dispatch.py`): each backend has `not_supported_reasons`, and the first backend that passes is used.
2. **Device-side signal synchronization** (`ops/sequence_parallel_fused_ops.py`): IPC events need inter-process signaling at launch, so launch becomes a barrier → symmetric-memory counters are incremented/waited on by kernels. The wait is on a separate high-priority stream.
3. **Overlapping communication and computation**: a memcpy-dedicated stream + two compute streams alternating a matmul per rank.
4. **Triton kernels**: RMSNorm, RoPE, split-K decoding, merging.

## Anti-patterns
- Launch barrier of old versions of IPC events (documented).
- The dispatcher may silently fall back to a slow backend.

## Use in training
In multi-GPU simulation and training, use device-side flags for synchronization and start computation right away for each communication piece.

## Sources
- https://github.com/facebookresearch/xformers/blob/25217ff933c4d6d29dcc4e26d487ab8e1c327fc1/xformers/ops/sequence_parallel_fused_ops.py
- https://github.com/facebookresearch/xformers/blob/25217ff933c4d6d29dcc4e26d487ab8e1c327fc1/xformers/ops/fmha/dispatch.py
- https://github.com/facebookresearch/xformers/blob/25217ff933c4d6d29dcc4e26d487ab8e1c327fc1/xformers/ops/_triton/rmsnorm_kernels.py
