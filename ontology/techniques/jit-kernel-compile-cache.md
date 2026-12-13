# CodeCache: lookups under shared_lock (`jit-kernel-compile-cache`)

- Category: `jit-compilation`
- Bottleneck: `developer-time`, `lock-contention`, `recompilation`
- Repositories: 5

Also known as: Cache key = length-prefixed FNV-1a(extra_signature, nvcc --version, effective flags, post_hook, source + tracked include tree) / CodeCache - look up under a shared_lock, and only on a miss create with one thread using unique_lock + promise/shared_future while the others wait on the future / Descriptor CRC32 hash -> fixed-capacity registry (linear probing); generation skipped on repeat requests for the same shape / JIT-compile CUDA kernels on first use per shape and dtype with a disk cache (tvm-ffi) / Primitive cache - keep generated primitives in an LRU by key (operation, shape, attributes) to avoid JIT regeneration

## Cases

### [deepseek-ai/DeepJIT](../../analyses/deepseek-ai__DeepJIT.md)

- Evidence: [README.md · Cache-key and artifact rules](https://github.com/deepseek-ai/DeepJIT/blob/c1d103f455beace5b3d79f94581acbd88877f1e7/README.md), [include/deep_jit/utils/hash.hpp · hash](https://github.com/deepseek-ai/DeepJIT/blob/c1d103f455beace5b3d79f94581acbd88877f1e7/include/deep_jit/utils/hash.hpp)
- Use in training: In training with shape-specialized JIT kernels, avoid recompiling on every restart.
- Pitfalls: Implicit inputs like NVCC_PREPEND_FLAGS and CPATH are not in the key — use extra_signature.

### [libxsmm/libxsmm](../../analyses/libxsmm__libxsmm.md)

- Evidence: [src/libxsmm_main.c · internal_registry / libxsmm_crc32 / LIBXSMM_CAPACITY_REGISTRY](https://github.com/libxsmm/libxsmm/blob/55c1e2da67b047420091eadf7b56898a861933ef/src/libxsmm_main.c)
- Use in training: Dispatch outside the hot loop and hold the function pointer; only call inside the loop
- Pitfalls: Collisions increase near registry capacity (comment)

```
libxsmm_crc32(LIBXSMM_HASH_SEED, desc, LIBXSMM_MIN(size_desc, size)), LIBXSMM_CAPACITY_REGISTRY);
i = LIBXSMM_MOD2(i + 1, LIBXSMM_CAPACITY_REGISTRY);
```

### [pytorch/FBGEMM](../../analyses/pytorch__FBGEMM.md)

- Evidence: [src/CodeCache.h · CodeCache::getOrCreate](https://github.com/pytorch/FBGEMM/blob/9419988a6dec73ef0f6c9a92e288e17f6671a341/src/CodeCache.h)
- Use in training: Eliminates duplicate generation and write-lock contention when several threads first use the same kernel or resource

```
folly::F14FastMap<KEY, std::shared_future<VALUE>> values_;
std::shared_lock<std::shared_timed_mutex> sharedLock(mutex_);
...
std::unique_lock<std::shared_timed_mutex> uniqueLock(mutex_);
std::promise<VALUE> returnPromise;
```

### [sgl-project/sglang](../../analyses/sgl-project__sglang.md)

- Evidence: [python/sglang/kernels/jit/__init__.py · module docstring](https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/kernels/jit/__init__.py), [python/sglang/kernels/jit/csrc/speculative/l2_prefetch.cuh · L2PrefetchKernel::run](https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/kernels/jit/csrc/speculative/l2_prefetch.cuh)
- Use in training: Bake template constants (head count, dimensions) in by JIT to make and cache specialized kernels (the same family as nvrtc-runtime-cache)
- Pitfalls: First-call latency - warmup needed at server startup

### [uxlfoundation/oneDNN](../../analyses/uxlfoundation__oneDNN.md)

- Evidence: [src/common/primitive_cache.cpp · primitive cache](https://github.com/uxlfoundation/oneDNN/blob/524046ff905374b6403985c0b0d868b08f07587d/src/common/primitive_cache.cpp), [doc/functional_api/caching/primitive_cache.md · docs](https://github.com/uxlfoundation/oneDNN/blob/524046ff905374b6403985c0b0d868b08f07587d/doc/functional_api/caching/primitive_cache.md)
- Use in training: Bucket variable batches into a few sizes to keep cache hits
- Pitfalls: If shapes change every time the cache capacity is exceeded and entries keep being evicted - shape bucketing needed

```
To mitigate primitive creation overhead, oneDNN provides the primitive cache
which automatically caches created primitives to avoid repeating JIT compilation
```

