# Store Adam first/second moments as 8-bit/4-bit with blockwise scales + dynamic code map (qmap), or FP8 (`quantized-optimizer-state`)

- Category: `memory-saving`
- Bottleneck: `memory-bandwidth`, `optimizer-state-memory`
- Repositories: 2

Also known as: Store Adam 1st/2nd moments as blockwise dynamic-quantile 8-bit; dequantize and re-quantize inside the kernel / Store Adam first and second moments with per-block scales + a dynamic code table (qmap) as 8-bit/4-bit or FP8, with the update unpacked to FP32, lerped and requantized in a single per-parameter function under torch.compile (fullgraph)

## Cases

### [bitsandbytes-foundation/bitsandbytes](../../analyses/bitsandbytes-foundation__bitsandbytes.md)

- Evidence: [csrc/kernels.cu · kOptimizerStatic8bit2StateBlockwise](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/csrc/kernels.cu)
- Use in training: In full fine-tuning and policy training, cut optimizer state from fp32 8 bytes to 2 bytes per parameter
- Pitfalls: NaN/Inf gradient elements set state to 0 (skipped)
- Pitfalls: Block absmax must be re-reduced after the update, so two block-level syncs

```
s2_vals[j] = smem_quantiles2[lane_id][c2s[j]] * absmax2[i / BLOCK_SIZE];
s2_vals[j] = (s2_vals[j] * beta2) + (((1.0f - beta2) * g_val * g_val));
s1_vals[j] = smem_quantiles1[lane_id][c1s[j]] * absmax1[i / BLOCK_SIZE];
new_local_abs_max1 = BlockReduce1(reduce1).Reduce(new_local_abs_max1, BNB_MAX_OP);
```

### [pytorch/ao](../../analyses/pytorch__ao.md)

- Evidence: [torchao/optim/subclass_8bit.py · OptimState8bit](https://github.com/pytorch/ao/blob/1557759094a9967f491a1e9df9fe8d31dfe30b94/torchao/optim/subclass_8bit.py), [torchao/optim/adam.py · single_param_adam](https://github.com/pytorch/ao/blob/1557759094a9967f491a1e9df9fe8d31dfe30b94/torchao/optim/adam.py)
- Effect: claim: ViT-H peak memory 12.23GB -> 8.33GB (8-bit) / 7.72GB (4-bit), similar throughput; source: torchao/optim/README.md; conditions: 4070Ti SUPER, BF16 AMP, batch 8
- Use in training: In large policy and value-network training, cut optimizer-state memory 2-4x to grow batch and model
- Pitfalls: 4-bit does not implement the paper's second-moment rank-1 normalization
- Pitfalls: The FP8 optimizer needs CC 8.9 or higher
- Pitfalls: Calls a separately compiled function per parameter - may launch more than a fused foreach kernel (inferred)

```
torch.compile(single_param_adam, fullgraph=True, dynamic=False)(...)
exp_avg_f32 = exp_avg.float().lerp(grad_f32, 1 - beta1)
exp_avg_sq_f32 = exp_avg_sq.float().lerp(grad_f32.square(), 1 - beta2)
```

