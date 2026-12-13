# Roll per-tensor amax history (default 1024) and set next-step scale by max/most_recent (`fp8-delayed-scaling`)

- Category: `low-precision-training`
- Bottleneck: `compute-bound`, `launch-overhead`, `memory-bandwidth`, `numerical-drift`
- Repositories: 3

Also known as: FP8 for nn.Linear GEMM with torchao Float8 Linear (tensorwise/rowwise scales) / Per-tensor FP32 scales — activations use the previous step's amax (recorded via atomic_max in the epilogue), inputs/grads static powers of 2, weights 12% headroom / Roll a per-tensor amax history (default 1024) and decide the next step's scale by max/most_recent - scale = (FP8_MAX/amax)/2^margin, all tensors updated in one bulk kernel

## Cases

### [KellerJordan/modded-nanogpt](../../analyses/KellerJordan__modded-nanogpt.md)

- Evidence: [track_1_short/perf/kernels/mlp.py · linear_relu_square_kernel / WEIGHT_SCALE_HEADROOM](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/perf/kernels/mlp.py)
- Use in training: Run MLP/QKV GEMMs in FP8 on H100-class GPUs. e4m3 forward, e5m2 for backward gradients.
- Pitfalls: e4m3fn overflow is NaN not inf — always clamp (448/57344) before FP8 cast.
- Pitfalls: gradient GEMMs use use_fast_accum=False (else NaN).

```
q0 = tl.minimum(c0_post.to(tl.float32) * inv_post_scale, 448.0).to(tl.float8e4nv)
...
tl.atomic_max(post_amax_ptr, tile_max)
q0 = tl.maximum(tl.minimum(c0f * inv_dpre_scale, 57344.0), -57344.0).to(tl.float8e5)
```

### [NVIDIA/TransformerEngine](../../analyses/NVIDIA__TransformerEngine.md)

- Evidence: [transformer_engine/common/recipe/__init__.py · DelayedScaling](https://github.com/NVIDIA/TransformerEngine/blob/4885d2cd3ad9074230e30abdb618a3aaedd57a48/transformer_engine/common/recipe/__init__.py), [transformer_engine/common/recipe/delayed_scaling.cu · amax_and_scale_update_impl::kernel_bulk](https://github.com/NVIDIA/TransformerEngine/blob/4885d2cd3ad9074230e30abdb618a3aaedd57a48/transformer_engine/common/recipe/delayed_scaling.cu)
- Use in training: Basic form of FP8 training. Sets scales from previous-step statistics with no in-step sync, so the GPU never stalls
- Pitfalls: HYBRID format = E4M3 forward (max 448), E5M2 backward - gradients need more range
- Pitfalls: Kernel parameters are split into tensor groups and launched to fit the constant-memory limit (32KB, 4KB in old versions)
- Pitfalls: If amax is so small that scale becomes inf, clamp to the FP32 max

```
// Roll amax history
a = (i < length - 1) ? amax_history[(i + 1) * stride] : last_amax;
__syncthreads();  // In case roll is in-place
updated_amax_history[i * stride] = (i > 0) ? a : 0;
// When the amax is too tiny that the scale becoming infinite in FP32, we set the scale to the max value of FP32.
```

### [pytorch/torchtitan](../../analyses/pytorch__torchtitan.md)

- Evidence: [docs/benchmarks/llama3_h100_202412_torchtitan.md · Table 1 (FSDP + torch.compile + Float8)](https://github.com/pytorch/torchtitan/blob/e5d06e9546f3abb5ed807706765b902e0e568fd8/docs/benchmarks/llama3_h100_202412_torchtitan.md)
- Effect: claim: 6,667 -> 8,532 TPS/GPU (+28%); source: docs/benchmarks/llama3_h100_202412_torchtitan.md; conditions: Llama 3.1 8B, 8xH100, compile on
- Use in training: For models dominated by Linear on H100 or newer, FP8 together with compile.
- Pitfalls: rowwise has good accuracy but the gain with AsyncTP is small (1.04-1.06x).

