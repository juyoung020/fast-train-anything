# Compute MoE expert SwiGLU with per-token (1x32) FP8 quantization, top-k weight multiply, and clamp factors in one kernel (backward fused too) (`fused-swiglu-per-token-quant`)

- Category: `kernel-fusion`
- Bottleneck: `memory-bandwidth`, `memory-roundtrip`
- Repositories: 1

Also known as: Compute MoE expert SwiGLU and in the same kernel apply per-token (1x32) FP8 quantization, top-k weight multiply and clamp coefficients (backward fused too)

## Cases

### [deepseek-ai/TileKernels](../../analyses/deepseek-ai__TileKernels.md)

- Evidence: [tile_kernels/quant/swiglu_forward_kernel.py · swiglu_forward_and_per_token_cast_impl](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/quant/swiglu_forward_kernel.py), [tile_kernels/quant/swiglu_backward_kernel.py · swiglu_backward](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/quant/swiglu_backward_kernel.py)
- Use in training: In FP8 MoE training, eliminate the activation -> BF16 store -> quantize round trip.

