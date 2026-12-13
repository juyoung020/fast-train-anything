# Group parameters into fixed-size chunks used as the unit of communication and movement (`chunk-based-heterogeneous-placement`)

- Category: `memory-saving`
- Bottleneck: `memory-capacity`, `pcie-transfer`
- Repositories: 1

Also known as: Group parameters into fixed-size chunks as communication/movement units; track memory in warmup steps → predict non-model memory for the next interval to compute GPU headroom, evict to CPU the 'chunk reused furthest in the future' first, async-prefetch the next chunks up to max_prefetch

## Cases

### [hpcaitech/ColossalAI](../../analyses/hpcaitech__ColossalAI.md)

- Evidence: [colossalai/zero/gemini/placement_policy.py · AutoPlacementPolicy.evict_tensors / _sort_can_evict_chunks / StaticPlacementPolicy.get_prefetch_chunks](https://github.com/hpcaitech/ColossalAI/blob/5c50b03a0f770adb0accb193d1e44ba3f82bd0b4/colossalai/zero/gemini/placement_policy.py), [colossalai/zero/gemini/chunk/chunk.py · Chunk](https://github.com/hpcaitech/ColossalAI/blob/5c50b03a0f770adb0accb193d1e44ba3f82bd0b4/colossalai/zero/gemini/chunk/chunk.py)
- Use in training: In single-GPU training with tight GPU memory, evict by 'next use time' (Belady approximation) to minimize offload cost.
- Pitfalls: no compute_list during warmup so no prefetching.
- Pitfalls: predictions fail if execution order differs per step.

```
max_cuda_non_model_data_per_period = self.mem_stats_collector.next_period_non_model_data_usage("cuda")
cuda_capacity *= self._steady_cuda_cap_ratio
total_cuda_model_data = cuda_capacity - max_cuda_non_model_data_per_period
...
to_free_chunks = self._sort_can_evict_chunks(tuple(to_free_chunks), compute_idx, tuple(compute_list))
```

