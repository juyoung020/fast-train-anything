# @tensor_cache reuses chunk index/offset preprocessing for the same cu_seqlens (no per-layer recomputation) (`preprocessing-result-cache`)

- Category: `preprocessing-reduction`
- Bottleneck: `host-sync`, `launch-overhead`, `preprocessing-cost`
- Repositories: 1

Also known as: @tensor_cache reuses chunk index/offset preprocessing for the same cu_seqlens (no per-layer recompute)

## Cases

### [fla-org/flash-linear-attention](../../analyses/fla-org__flash-linear-attention.md)

- Evidence: [fla/ops/utils/index.py · @tensor_cache prepare_chunk_offsets](https://github.com/fla-org/flash-linear-attention/blob/761f54ea5d590c6295c4eed0385bdece666cbf89/fla/ops/utils/index.py)
- Use in training: Build batch metadata (boundaries, indices) once per step and share it across all layers
- Pitfalls: Cache key is based on tensor identity — a new tensor with the same contents is recomputed (inferred)

