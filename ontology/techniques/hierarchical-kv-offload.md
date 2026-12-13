# Tier GPU KV out to host memory and external storage (HiCache), asynchronously reloading on reuse (`hierarchical-kv-offload`)

- Category: `kv-cache`
- Bottleneck: `kv-cache-memory`, `pcie-transfer`, `wallclock-eval-cost`
- Repositories: 2

Also known as: Extend GPU KV in tiers to host memory and external storage (HiCache), with asynchronous load when reused / Tiered offload and reuse GPU KV → pinned CPU memory → local storage (GDS) → remote backend

## Cases

### [LMCache/LMCache](../../analyses/LMCache__LMCache.md)

- Evidence: [lmcache/v1/memory_management.py · _resolve_pinned_alloc_free, PinnedAllocFree](https://github.com/LMCache/LMCache/blob/c8aea156c6f03d316825305415a9ca3926c3e740/lmcache/v1/memory_management.py), [lmcache/v1/gpu_connector/gds_backends/cufile.py · cufile backend](https://github.com/LMCache/LMCache/blob/c8aea156c6f03d316825305415a9ca3926c3e740/lmcache/v1/gpu_connector/gds_backends/cufile.py)
- Use in training: In RL/eval that reuses the same system prompt or documents, store prefill KV down to disk to eliminate recompute
- Pitfalls: pinned memory must use hugepage and NUMA-local allocation (alloc_hugepage_pinned_numa_ptr) to reach H2D bandwidth

### [sgl-project/sglang](../../analyses/sgl-project__sglang.md)

- Evidence: [python/sglang/srt/mem_cache/memory_pool_host.py · LogicalHostPool, DeepSeekV4PagedHostPool(HostKVCache)](https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/srt/mem_cache/memory_pool_host.py), [python/sglang/kernels/jit/csrc/kvcacheio/hicache.cuh · load_nc](https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/kernels/jit/csrc/kvcacheio/hicache.cuh)
- Use in training: In long-context RL, move prefix KV that does not fit on the GPU down to the host and reuse it
- Pitfalls: The transfer unit (group bytes) must be 128B-aligned for the CUDA path to vectorize (pick_group_bytes)

