# Preallocate max-length KV cache and overwrite positions via dynamic_update_slice for fixed shapes (no realloc/concat), with choice of K sequence-axis position (`static-kv-cache-inplace-update`)

- Category: `kv-cache`
- Bottleneck: `memory-roundtrip`, `recompilation`
- Repositories: 1

Also known as: Preallocate KV cache at max length and overwrite only positions via dynamic_update_slice for fixed shapes (no realloc/concat), selectable K sequence-axis position

## Cases

### [google-ai-edge/litert-torch](../../analyses/google-ai-edge__litert-torch.md)

- Evidence: [litert_torch/generative/export_hf/core/cache.py · _update_kv_impl / LiteRTLMCacheLayer (k_ts_idx)](https://github.com/google-ai-edge/litert-torch/blob/fa6b3d3f4f342a3fa0d1accf4f3ced47e47adbfe/litert_torch/generative/export_hf/core/cache.py)
- Use in training: Update transformer policy KV in a fixed-size buffer by position during rollouts; fixed shapes, no recompilation
- Pitfalls: Sliding-window attention updates separately (_update_kv_sliding_impl), passing ring-buffer flag to the backend

```
KeyCache = Shaped[Tensor, "1 BK S H"] | Shaped[Tensor, "1 BK H S"]   # supports both sequence-axis positions
k_slice_indices = _get_slice_indices(positions.clone(), cache_dim, k_ts_idx)
k = tfl_dus.dynamic_update_slice(key_state, k_slice, k_slice_indices)
# on GPU replaced by gpu_cache_update.cache_update composite (apply_gpu_composites)
```

