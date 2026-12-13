# Gather amax of all FP8 tensors into a global buffer, torch.cat, one all-reduce(MAX) + one fused amax/scale update kernel (`batched-amax-reduction`)

- Category: `thread-sync-reduction`
- Bottleneck: `communication`, `host-sync`, `launch-overhead`
- Repositories: 1

Also known as: Collect all FP8 tensors' amax in a global buffer, torch.cat, then 1 all-reduce (MAX) + 1 fused amax/scale update kernel

## Cases

### [NVIDIA/TransformerEngine](../../analyses/NVIDIA__TransformerEngine.md)

- Evidence: [transformer_engine/pytorch/quantization.py · FP8GlobalStateManager.reduce_and_update_fp8_tensors](https://github.com/NVIDIA/TransformerEngine/blob/4885d2cd3ad9074230e30abdb618a3aaedd57a48/transformer_engine/pytorch/quantization.py)
- Use in training: Bundle statistics syncs that issue small all-reduces and small kernels per layer (normalization stats, amax, reward normalization) into one buffer and one call
- Pitfalls: With reduce_amax=True, the same module must not be called twice within one autocast
- Pitfalls: If amax_compute_algo is a user function, it takes the slow unfused path (NVTE_UNFUSED_FP8_UPDATE) instead of the fused one

```
contiguous_amax = torch.cat(amax_buffer)
cls.reduce_tensor_across_group_op_max(contiguous_amax, group)
tex.fused_amax_and_scale_update_after_reduction(
    contiguous_amax, qstate.global_amax_history_buffer[buffer_key],
    qstate.global_scale_buffer[buffer_key], recipe.amax_compute_algo, ...)
```

