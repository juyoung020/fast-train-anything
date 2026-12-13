# Read CPU topology (cache-sharing groups), place workers in groups, and split work among cache-sharing neighbors via constructive_sharing_mask (`thread-affinity-pinning`)

- Category: `cpu-parallel`
- Bottleneck: `cache-miss`, `memory-bandwidth`, `thread-oversubscription`
- Repositories: 3

Also known as: Pin worker threads to cores + split processes per NUMA node / Pin worker threads to the given CPU (or, if none, the CPU nearest the GPU via nvmlDeviceGetCpuAffinity) / Read CPU topology (cache-sharing groups), place workers in groups and split work among cache-sharing neighbors via constructive_sharing_mask

## Cases

### [NVIDIA/DALI](../../analyses/NVIDIA__DALI.md)

- Evidence: [docs/advanced_topics_performance_tuning.rst · Thread Affinity (DALI_AFFINITY_MASK)](https://github.com/NVIDIA/DALI/blob/f0763b404c0dcc223d2e4c23c298ee9b489251f0/docs/advanced_topics_performance_tuning.rst), [dali/pipeline/util/thread_pool.cc · ThreadPool](https://github.com/NVIDIA/DALI/blob/f0763b404c0dcc223d2e4c23c298ee9b489251f0/dali/pipeline/util/thread_pool.cc)
- Use in training: Pin data-loader and env worker threads to cores on the GPU's NUMA node and keep their count at or below the core count

### [iree-org/iree](../../analyses/iree-org__iree.md)

- Evidence: [runtime/src/iree/task/topology.c · iree_task_topology_initialize](https://github.com/iree-org/iree/blob/d7527a5cff72bee3e268349bf6a2d6a28a01e428/runtime/src/iree/task/topology.c), [runtime/src/iree/task/worker.c · constructive_sharing_mask](https://github.com/iree-org/iree/blob/d7527a5cff72bee3e268349bf6a2d6a28a01e428/runtime/src/iree/task/worker.c)
- Use in training: Place env workers per L2/L3 sharing group so threads touching the same data share cache

### [sail-sg/envpool](../../analyses/sail-sg__envpool.md)

- Evidence: [envpool/core/async_envpool.h · AsyncEnvPool ctor (thread_affinity_offset, pthread_setaffinity_np)](https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/envpool/core/async_envpool.h), [benchmark/numa_test.sh · numactl --cpunodebind=$i --membind=$i](https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/benchmark/numa_test.sh)
- Effect: claim: 256-core Atari async 891,286 -> numa+async 1,069,922 FPS; source: README.md; conditions: DGX-A100
- Use in training: On multi-socket servers, launch one training process and environment pool per socket to eliminate remote memory access
- Pitfalls: Linux only (#ifdef __linux__)

```
std::size_t cid = (thread_affinity_offset + tid) % processor_count;
CPU_SET(cid, &cpuset);
pthread_setaffinity_np(workers_[tid].native_handle(), sizeof(cpu_set_t), &cpuset);
```

