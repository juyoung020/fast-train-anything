# Fuse RMSNorm/LayerNorm/SwiGLU/GeGLU/RoPE into row-wise Triton kernels, storing only rstd and recomputing in backward (`fused-norm-and-activation`)

- Category: `kernel-fusion`
- Bottleneck: `activation-memory`, `memory-bandwidth`
- Repositories: 3

Also known as: Fused LayerNorm (contrib uses per-row-size kernel trait templates + half-CUDA backward) / Triton RMSNorm, RoPE (padded) and SwiGLU fusion

## Cases

### [NVIDIA/apex](../../analyses/NVIDIA__apex.md)

- Evidence: [apex/contrib/csrc/layer_norm/ln_fwd_kernels.cuh · ln_fwd_kernel](https://github.com/NVIDIA/apex/blob/dd26d1c2da71fe2b93242976c2e1c69b7e4dc991/apex/contrib/csrc/layer_norm/ln_fwd_kernels.cuh), [apex/contrib/csrc/layer_norm/ln_kernel_traits.h · Kernel_traits](https://github.com/NVIDIA/apex/blob/dd26d1c2da71fe2b93242976c2e1c69b7e4dc991/apex/contrib/csrc/layer_norm/ln_kernel_traits.h)
- Use in training: Normalization kernels specialized per fixed hidden size

### [facebookresearch/xformers](../../analyses/facebookresearch__xformers.md)

- Evidence: [xformers/ops/_triton/rmsnorm_kernels.py · rmsnorm kernel](https://github.com/facebookresearch/xformers/blob/25217ff933c4d6d29dcc4e26d487ab8e1c327fc1/xformers/ops/_triton/rmsnorm_kernels.py), [xformers/ops/_triton/rope_padded_kernels.py · rope_padded](https://github.com/facebookresearch/xformers/blob/25217ff933c4d6d29dcc4e26d487ab8e1c327fc1/xformers/ops/_triton/rope_padded_kernels.py)
- Use in training: Fuse normalization and positional encoding

### [linkedin/Liger-Kernel](../../analyses/linkedin__Liger-Kernel.md)

- Evidence: [src/liger_kernel/ops/rms_norm.py · _rms_norm_forward_kernel (casting_mode, RSTD_ptr)](https://github.com/linkedin/Liger-Kernel/blob/48edc7003b9abffa75bae2fd1e595ac16971d1f0/src/liger_kernel/ops/rms_norm.py), [src/liger_kernel/ops/swiglu.py · swiglu kernel (Blackwell column tiling)](https://github.com/linkedin/Liger-Kernel/blob/48edc7003b9abffa75bae2fd1e595ac16971d1f0/src/liger_kernel/ops/swiglu.py), [src/liger_kernel/ops/fused_add_rms_norm.py · residual add + RMSNorm fusion](https://github.com/linkedin/Liger-Kernel/blob/48edc7003b9abffa75bae2fd1e595ac16971d1f0/src/liger_kernel/ops/fused_add_rms_norm.py)
- Use in training: Merge normalization, activation, and residual to cut HBM round trips and store only statistics
- Pitfalls: FP32 cast placement differs by model (Llama casts only rstd to FP32, Gemma casts everything), so accuracy checks are required
- Pitfalls: H100 tuning (one row = one block) lacks occupancy on Blackwell wide rows -> 2D grid of 1024-column tiles (swiglu.py comment)

```
rstd = rsqrt(mean_square + eps)
tl.store(rstd_base, rstd)          # store only one statistic for backward
casting_mode: tl.constexpr         # Llama/Gemma casting rules as a compile-time constant
```

