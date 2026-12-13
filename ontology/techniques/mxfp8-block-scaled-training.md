# Block-scaled quantization: MXFP8 has an E8M0 scale per 32 elements, NVFP4 an E4M3 scale per 16 + FP32 global scale (`mxfp8-block-scaled-training`)

- Category: `low-precision-training`
- Bottleneck: `compute-bound`, `memory-bandwidth`, `numerical-drift`, `tensor-core-underuse`
- Repositories: 3

Also known as: Block-scaled quantization - MXFP8 uses an E8M0 scale per 32 elements, NVFP4 uses an E4M3 scale per 16 elements + FP32 global scale; scale=round_up(amax/vmax) / FP8 recipes - delayed scaling (amax history) vs current scaling, MXFP8 32-blocks E8M0 / MXFP8 - E8M0 (power-of-two) scale per 32 contiguous elements, both row-wise and column-wise quantized copies made directly from the high-precision input to avoid double-quantization error

## Cases

### [NVIDIA/TransformerEngine](../../analyses/NVIDIA__TransformerEngine.md)

- Evidence: [transformer_engine/common/recipe/__init__.py · MXFP8BlockScaling](https://github.com/NVIDIA/TransformerEngine/blob/4885d2cd3ad9074230e30abdb618a3aaedd57a48/transformer_engine/common/recipe/__init__.py), [transformer_engine/common/cast/mxfp8/quantize_mxfp8.cuh · quantize_mxfp8_kernel](https://github.com/NVIDIA/TransformerEngine/blob/4885d2cd3ad9074230e30abdb618a3aaedd57a48/transformer_engine/common/cast/mxfp8/quantize_mxfp8.cuh)
- Use in training: Block-scaled FP8 training more robust to outliers than per-tensor scaling on Blackwell-class hardware
- Pitfalls: Transposing the row-wise quantized copy for column-wise use changes the numbers - quantize the transposed copy separately from the original
- Pitfalls: Scale tensors must be rearranged to the swizzled layout the GEMM requires (swizzle.cuh)

```
Each group of 32 consecutive values is scaled together using their own scaling
factor. The type of the scaling factor is E8M0 ... equivalent to scaling by a power of 2.
... during the quantization both versions are computed from the high precision input
```

### [NVIDIA/cudnn-frontend](../../analyses/NVIDIA__cudnn-frontend.md)

- Evidence: [docs/operations/BlockScaling.md · block_scale_quantize](https://github.com/NVIDIA/cudnn-frontend/blob/d7bf98fe0f02aa17ff2fb7cb248a623f8c6c3ca3/docs/operations/BlockScaling.md)
- Use in training: Preparing FP8/FP4 training GEMM inputs on Blackwell.
- Pitfalls: A block-scaled tensor and its transpose give different numbers, so both must be re-quantized from high precision

```
scale = quantize_round_up(amax(vals) / vmax_otype)
output = quantize_round_to_even(vals / scale)
```

### [ref/nvidia](../../analyses/ref__nvidia-nvfp4-fp8-megatron-moe.md)

- Evidence: [https://developer.nvidia.com/blog/floating-point-8-an-introduction-to-efficient-lower-precision-ai-training/ · FP8 recipes](https://developer.nvidia.com/blog/floating-point-8-an-introduction-to-efficient-lower-precision-ai-training/)
- Effect: claim: FP8 end to end 10-25% in large MoE, ~16 GB (12%) saved by storing FP8 activations; source: https://arxiv.org/html/2603.07685v2; conditions: ''
- Use in training: Tensor scaling on Hopper, MXFP8 on Blackwell.
- Pitfalls: With delayed scaling, momentary spikes contaminate the history

