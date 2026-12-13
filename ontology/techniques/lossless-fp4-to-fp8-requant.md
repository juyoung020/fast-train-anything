# Losslessly requantize (1x32) FP4 E2M1 blocks into (32x32) FP8 E4M3 blocks (for the transposed layout in backward) (`lossless-fp4-to-fp8-requant`)

- Category: `quantization`
- Bottleneck: `memory-roundtrip`
- Repositories: 1

## Cases

### [deepseek-ai/TileKernels](../../analyses/deepseek-ai__TileKernels.md)

- Evidence: [tile_kernels/quant/per_block_cast_lossless_kernel.py · per_block_cast_lossless](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/quant/per_block_cast_lossless_kernel.py)
- Use in training: Convert FP4 forward tensors to FP8 for backward GEMMs without restoring to BF16.
- Pitfalls: Only in (1,32)/out (32,32), num_tokens % 32 == 0.

