# Per-NUMA-node subpools: bind threads and memory to nodes (numa_bind, hwloc), per-node weight copies and work distribution (NumaJobDistributor) (`numa-cpu-binding`)

- Category: `thread-sync-reduction`
- Bottleneck: `cache-miss`, `memory-bandwidth`, `straggler`, `tail-latency`, `thread-oversubscription`
- Repositories: 2

Also known as: Per-NUMA-node sub-pools — bind threads and memory to nodes (numa_bind, hwloc) with per-node weight copies and job distribution (NumaJobDistributor) / Pin GPU processes to nearby CPU sockets and memory with numactl --cpunodebind/--membind to reduce GPU queueing latency variance

## Cases

### [NVIDIA-NeMo/Megatron-Bridge](../../analyses/NVIDIA-NeMo__Megatron-Bridge.md)

- Evidence: [docs/performance-guide.md · Bind CPU memory for GPU processes](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/2e5d458814049b7b4d9bbd20ec1ce5955d70dda8/docs/performance-guide.md)
- Use in training: Pin per-process CPU and memory affinity on multi-GPU nodes.

```
numactl --cpunodebind=$((SLURM_LOCALID/4)) --membind=$((SLURM_LOCALID/4)) <run script>
```

### [kvcache-ai/ktransformers](../../analyses/kvcache-ai__ktransformers.md)

- Evidence: [kt-kernel/cpu_backend/worker_pool.h · set_to_numa, set_memory_to_numa, NumaJobDistributor](https://github.com/kvcache-ai/ktransformers/blob/48c983a37f7896a4f1956c0f6a2bc5963b32232f/kt-kernel/cpu_backend/worker_pool.h)
- Use in training: On 2-socket servers, bind CPU-side work (envs, preprocessing, CPU experts) per socket
- Pitfalls: Cross-node memory access loses much bandwidth, and replicating weights per node doubles memory (estimate)

```
inline void set_to_numa(int this_numa) {
  struct bitmask* mask = numa_bitmask_alloc(numa_num_configured_nodes());
  numa_bitmask_setbit(mask, this_numa);
  numa_bind(mask);
```

