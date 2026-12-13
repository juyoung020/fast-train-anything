# Sort by length within a chunk, stride-distribute to DP ranks, pad microbatches only to their own max length (`sort-stride-dynamic-batch`)

- Category: `scheduling-batching`
- Bottleneck: `compute-bound`, `load-imbalance`
- Repositories: 1

Also known as: Sort by length within a chunk and stride-distribute to DP ranks, padding each microbatch only to the max length inside it

## Cases

### [NVIDIA-NeMo/RL](../../analyses/NVIDIA-NeMo__RL.md)

- Evidence: [docs/design-docs/sequence-packing-and-dynamic-batching.md · BatchedDataDict.shard_by_batch_size / make_microbatch_iterator_with_dynamic_shapes](https://github.com/NVIDIA-NeMo/RL/blob/8f1d9b8179da91c51474bf3703279e8e7821e5eb/docs/design-docs/sequence-packing-and-dynamic-batching.md)
- Use in training: Even for models that cannot use packing, group similar lengths to reduce padding and balance ranks

```
chunk_idx_indices = sorted(range(batch_size), key=lambda i: chunk_seqlens[i])
# Stride sorted sequences across DP ranks for load balancing
chunk_idx_indices = [chunk_idx_indices[i::shards] for i in range(shards)]
```

