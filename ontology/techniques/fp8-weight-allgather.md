# In FSDP stack same-shape weights into one tensor to compute per-block FP8 scales at once (`fp8-weight-allgather`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `compute-bound`, `launch-overhead`, `network-bandwidth`
- Repositories: 3

Also known as: In FSDP, stack same-shape weights to compute per-block FP8 scales at once (amax MAX all-reduced over reduce_mesh), pre-attach to each parameter and cast to FP8 before all-gather / In FSDP2, cast weights to FP8 and then all-gather (half the communication), with all weight amax values precomputed in one all-reduce via _foreach_norm(inf)+stack / Make the FSDP2 weight all-gather itself float8 + stack all-layer amax at once to precompute scales (precompute_float8_dynamic_scale_for_fsdp)

## Cases

### [InternLM/xtuner](../../analyses/InternLM__xtuner.md)

- Evidence: [xtuner/v1/float8/fsdp_utils.py · _stack_and_precompute_tilewise_scales / tensor_to_per_block_fp8_devided_64_scales](https://github.com/InternLM/xtuner/blob/81d29f6eba845158c16f8219a8e3777d07ea1bcc/xtuner/v1/float8/fsdp_utils.py)
- Use in training: Halve FSDP communication with FP8 all-gather without launching a separate scale kernel per layer
- Pitfalls: stacking raises peak memory, so a separate chunked path exists
- Pitfalls: if a shard splits a 128 block boundary (split at 64), block amax must be all-reduced across ranks

```
w_scales = tensor_to_per_block_fp8_scales(weights_stack, reduce_mesh)
...
w._precomputed_scale = w_scales[i].clone()
```

### [pytorch/ao](../../analyses/pytorch__ao.md)

- Evidence: [torchao/float8/fsdp_utils.py · precompute_float8_dynamic_scale_for_fsdp / WeightWithDynamicFloat8CastTensor.fsdp_pre_all_gather](https://github.com/pytorch/ao/blob/1557759094a9967f491a1e9df9fe8d31dfe30b94/torchao/float8/fsdp_utils.py)
- Use in training: In data-parallel training, send weights in low precision and bundle per-layer amax computation with foreach for one synchronization
- Pitfalls: Only per-tensor scales are supported (per-row cannot be all-gathered)
- Pitfalls: 1/x must be raised to float64 for torch.compile and eager numerics to match

```
# inf-norm is equivalent to max(abs(w))
max_weights = torch._foreach_norm(weights, ord=math.inf)  # Partial
amax_tensor = torch.stack(max_weights)  # Partial
# clamp is dispatched through DTensor; it will issue a single all-reduce
amax_tensor = torch.clamp(amax_tensor, EPS)  # Replicate
amax_tensor = amax_tensor.to(torch.float64)   # for compile/eager numerical agreement
```

### [ref/meta](../../analyses/ref__meta-llama3-llama4-pytorch-blogs.md)

- Evidence: [https://pytorch.org/blog/training-using-float8-fsdp2/ · Float8 + FSDP2](https://pytorch.org/blog/training-using-float8-fsdp2/)
- Effect: claim: float8 all-gather adds ~5% on top of the FP8 compute gain; source: https://pytorch.org/blog/training-using-float8-fsdp2/; conditions: H100 128-512 GPUs
- Use in training: Halve FSDP communication volume.
- Pitfalls: tensorwise scales, attention stays bf16

