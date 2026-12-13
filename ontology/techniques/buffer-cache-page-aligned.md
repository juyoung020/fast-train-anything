# Page-aligned allocations + size-bucketed buffer cache reuse, reclaim under memory pressure, small buffers from heap (`buffer-cache-page-aligned`)

- Category: `memory-layout`
- Bottleneck: `memory-capacity`, `tail-latency`
- Repositories: 1

Also known as: Page-aligned buffers + per-size buffer cache reuse, cache reclaim under memory pressure, small buffers from a heap

## Cases

### [ml-explore/mlx](../../analyses/ml-explore__mlx.md)

- Evidence: [mlx/backend/metal/allocator.cpp · MetalAllocator::malloc](https://github.com/ml-explore/mlx/blob/245dac1470d9179e0de202fb14455556cbe539b4/mlx/backend/metal/allocator.cpp)
- Use in training: For GPU training buffers, manage allocation latency and memory pressure together with a caching allocator + a limit setting
- Pitfalls: Without setting a cache limit (set_cache_limit), it competes for unified memory with other processes

```
if (size > vm_page_size)
    size = vm_page_size * ((size + vm_page_size - 1) / vm_page_size);
MTL::Buffer* buf = buffer_cache_.reuse_from_cache(size);
block_limit_ = std::min(1.5 * max_rec_size, 0.95 * memsize);
```

