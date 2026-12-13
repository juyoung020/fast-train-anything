# For MoE grouped GEMM: per-row FP8 scales for offset-delimited variable-length groups in one Triton kernel on a 2D (row block x group) grid (`jagged-group-scale-kernel`)

- Category: `kernel-fusion`
- Bottleneck: `launch-overhead`, `load-imbalance`, `preprocessing-cost`
- Repositories: 1

Also known as: For MoE grouped GEMM - per-row FP8 scales for each variable-length group split by offsets, in one Triton kernel on a 2D (row block x group) grid, with blocks and warps autotuned

## Cases

### [pytorch/ao](../../analyses/pytorch__ao.md)

- Evidence: [torchao/prototype/moe_training/kernels/jagged_float8_scales.py · _triton_fp8_per_group_rowwise_scales_kernel](https://github.com/pytorch/ao/blob/1557759094a9967f491a1e9df9fe8d31dfe30b94/torchao/prototype/moe_training/kernels/jagged_float8_scales.py)
- Effect: claim: MXFP8 MoE layer Llama4 Scout ~1.45x, DeepSeekV3 ~1.25x; source: README.md; conditions: Whole MoE training prototype basis
- Use in training: Compute statistics of batches whose length differs per entity or group (variable episodes, MoE) in one go without per-group kernel repetition
- Pitfalls: A fake implementation must be registered with register_fake for torch.compile tracing

```
@triton.autotune(configs=kernel_configs_2D, key=["M", "N_GROUPS"])
# parallelize across rows and groups (offsets)
grid = lambda meta: (triton.cdiv(m, meta["BLOCK_SIZE"]), offsets.numel())
```

