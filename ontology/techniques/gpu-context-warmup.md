# Per-rank GPU selection (rank % gpu_per_node) + warm up the CUDA context with small matmul/QR/SVD (`gpu-context-warmup`)

- Category: `measurement`
- Bottleneck: `launch-overhead`, `measurement-error`
- Repositories: 1

## Cases

### [ArnauMiro/pyLowOrder](../../analyses/ArnauMiro__pyLowOrder.md)

- Evidence: [pyLOM/utils/gpu.py · gpu_device / gpu_warmup](https://github.com/ArnauMiro/pyLowOrder/blob/613ffcfb78cf0661c4c8d73ae6b0d643d658a09c/pyLOM/utils/gpu.py)
- Use in training: Pay cuBLAS/cuSOLVER handle and context creation before measurement so the first call does not pollute timing

