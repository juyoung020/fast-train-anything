# NVIDIA/TransformerEngine (low-precision recipe part)

## Overview
FP8/FP4 training library. This analysis is limited to quantization and scaling recipes and their kernels (attention and GEMM are in area_01). `transformer_engine/common/recipe/__init__.py` has 6 recipes: DelayedScaling, Float8CurrentScaling, MXFP8BlockScaling, Float8BlockScaling, NVFP4BlockScaling, CustomRecipe.

## Speed claims
Specific numbers in the repository README are not covered in this record (focused on recipe code).

## Techniques
### 1. Delayed scaling (`delayed_scaling.cu`)
- Keeps a per-tensor amax history (default 1024), decides amax with max or most_recent, scale=(FP8_MAX/amax)/2^margin.
- All tensors in a single `kernel_bulk` (grid = number of tensors); parameters are bundled to fit the constant-memory limit (32KB) and launched.
- HYBRID: E4M3 (448) forward, E5M2 backward.

### 2. One amax synchronization (`pytorch/quantization.py`)
```python
contiguous_amax = torch.cat(amax_buffer)
cls.reduce_tensor_across_group_op_max(contiguous_amax, group)
tex.fused_amax_and_scale_update_after_reduction(...)
```
Instead of an all-reduce per layer, they are bundled into one buffer for a single communication and kernel. Supplying a user-function amax algorithm falls back to the non-fused path.

### 3. MXFP8 / NVFP4 block scales
- MXFP8: E8M0 per 32 elements. Both row-wise and column-wise copies are quantized from the original (reusing a transpose gives double quantization error).
- NVFP4: two levels, 16-element E4M3 + tensor FP32. Weights use 16x16 2D blocks (same scale even when transposed). Gradients use stochastic rounding (Philox, number of rounds is a build constant), and inputs and gradients use a 16x16 RHT. 4over6 (compare 4/6 mapping candidates per block) is for RL and post-training.

### 4. Fused quantization + transpose kernel (`cast/nvfp4/quantize_transpose_nvfp4.cuh`)
128x128 chunks in 64x64 tiles, TMA `cp_async_bulk_tensor_2d_global_to_shared` + `mbarrier_arrive_expect_tx` multiple buffers. The input is read once and the amax, row-wise and column-wise quantized copies, and scales are all written.

### 5. Micro-batch weight cache (`pytorch/module/linear.py`)
`update_ws = is_first_microbatch is None or is_first_microbatch`: during gradient accumulation, weight quantization happens only in the first micro-batch. Device flag `skip_fp8_weight_update` for CUDA Graph.

## Use in training
- FP8 training: delayed scaling avoids synchronization within a step, and amax synchronization is one buffer and one call.
- When running several mini-batches with the same weights as in PPO, convert the weights only once (reduce preprocessing).
- Quantization preprocessing as a fused kernel that reads the original once, reducing GPU idle between GEMMs.

## Verification and measurement
`tests/pytorch/test_recipe.py` (recipe numbers), `test_custom_recipe.py`. Fused vs non-fused with `benchmarks/benchmark_rht_cast_swizzle_fusion.py`.

## Anti-patterns
A user-defined amax function → non-fused update, one kernel per tensor.

## Sources
- https://github.com/NVIDIA/TransformerEngine/blob/4885d2cd3ad9074230e30abdb618a3aaedd57a48/transformer_engine/common/recipe/__init__.py
- https://github.com/NVIDIA/TransformerEngine/blob/4885d2cd3ad9074230e30abdb618a3aaedd57a48/transformer_engine/common/recipe/delayed_scaling.cu
- https://github.com/NVIDIA/TransformerEngine/blob/4885d2cd3ad9074230e30abdb618a3aaedd57a48/transformer_engine/pytorch/quantization.py
- https://github.com/NVIDIA/TransformerEngine/blob/4885d2cd3ad9074230e30abdb618a3aaedd57a48/transformer_engine/common/cast/nvfp4/quantize_transpose_nvfp4.cuh
- https://github.com/NVIDIA/TransformerEngine/blob/4885d2cd3ad9074230e30abdb618a3aaedd57a48/transformer_engine/common/cast/nvfp4/core_nvfp4.cuh
- https://github.com/NVIDIA/TransformerEngine/blob/4885d2cd3ad9074230e30abdb618a3aaedd57a48/transformer_engine/pytorch/module/linear.py
