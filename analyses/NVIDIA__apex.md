# NVIDIA/apex analysis

## Overview
Mixed-precision and distributed training extension. Many features have since been absorbed into PyTorch, but it is valuable as the original code for multi_tensor_apply, fused optimizers and graph-capturable optimizers. Commit read: `dd26d1c`.

## Techniques
1. **multi_tensor_apply** (`csrc/multi_tensor_apply.cuh`): the table of addresses, sizes, `block_to_tensor` and `block_to_chunk` is passed as a kernel argument struct. Maximum tensor counts per depth {110,64,48,36,30,24}, block 320. When the table fills up, it launches, and the straddling tensor becomes entry 0 of the next batch.
2. **Fused Adam** (`csrc/multi_tensor_adam.cu`): ILP 4 register array, one load/store per element.
3. **Capturable optimizer**: `AdamCapturableFunctor` reads `*step`, `*lr` and `*inv_scale` on the device. `FusedAdam(capturable=True)` keeps lr as a GPU tensor.
4. **noop_flag**: on overflow, skip via a device flag with no host synchronization.
5. **Fused LayerNorm**: kernel trait templates per hidden size.

## Verification
`tests/` unit tests (comparison with a reference).

## Use in training
When capturing the whole training step in a CUDA Graph, keep optimizer scalars as device tensors; and the table structure that bundles hundreds of tensors into a single launch.

## Sources
- https://github.com/NVIDIA/apex/blob/dd26d1c2da71fe2b93242976c2e1c69b7e4dc991/csrc/multi_tensor_apply.cuh
- https://github.com/NVIDIA/apex/blob/dd26d1c2da71fe2b93242976c2e1c69b7e4dc991/csrc/multi_tensor_adam.cu
- https://github.com/NVIDIA/apex/blob/dd26d1c2da71fe2b93242976c2e1c69b7e4dc991/apex/optimizers/fused_adam.py
- https://github.com/NVIDIA/apex/blob/dd26d1c2da71fe2b93242976c2e1c69b7e4dc991/apex/contrib/csrc/layer_norm/ln_fwd_kernels.cuh
