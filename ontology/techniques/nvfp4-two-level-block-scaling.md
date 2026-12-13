# NVFP4: two-level 16-element block E4M3 scale + FP32 per-tensor global scale; weights use 16x16 2D block scales (same scale when transposed) (`nvfp4-two-level-block-scaling`)

- Category: `low-precision-training`
- Bottleneck: `memory-bandwidth`, `numerical-drift`, `tensor-core-underuse`
- Repositories: 2

Also known as: Microscale for FP4 MMA (m16n16k64) - pack activation and weight group scales into uint32 as 4x32 bundles matching the warp lane layout / NVFP4 - two levels: 16-element block E4M3 scale + tensor FP32 global scale; weights use 16x16 2D block scales (same scale when transposed)

## Cases

### [NVIDIA/TransformerEngine](../../analyses/NVIDIA__TransformerEngine.md)

- Evidence: [transformer_engine/common/recipe/__init__.py · NVFP4BlockScaling](https://github.com/NVIDIA/TransformerEngine/blob/4885d2cd3ad9074230e30abdb618a3aaedd57a48/transformer_engine/common/recipe/__init__.py), [transformer_engine/common/cast/nvfp4/quantize_transpose_nvfp4.cuh · quantize_transpose_nvfp4_kernel](https://github.com/NVIDIA/TransformerEngine/blob/4885d2cd3ad9074230e30abdb618a3aaedd57a48/transformer_engine/common/cast/nvfp4/quantize_transpose_nvfp4.cuh)
- Use in training: In FP4 training and RL post-training, keep forward/backward weights consistent with 2D block scales on weights
- Pitfalls: 4over6 (per block, pick the lower-error of the 4 and 6 mapping candidates) is for RL/post-training; the pretraining path used with RHT is not implemented

```
In level 1, each group of 16 consecutive values is scaled together using their own scaling
factor. The type of the scaling factor is E4M3 ... In level 2, a global per tensor FP32 scaling factor
- For weight tensors a variant of the NVFP4 quantization is used, where a single scaling factor is shared by a 2D block of 16x16 elements.
```

### [nunchux-ai/nunchaku](../../analyses/nunchux-ai__nunchaku.md)

- Evidence: [src/kernels/zgemm/gemm_w4a4.cuh · mma_fp4 / packed_amscale_t](https://github.com/nunchux-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/src/kernels/zgemm/gemm_w4a4.cuh)
- Effect: claim: RTX 5090 NVFP4 is about 3x BF16; source: README.md; conditions: FLUX
- Use in training: Use FP4 tensor cores on Blackwell consumer GPUs
- Pitfalls: Aborts with trap_no_fp4 on GPUs without FP4 support

```
// micro-scales for FP4 MMA
// each uint32_t is a 4*32 matrix of scales (for MMA of 64*32)
```

