# Reuse transfer slice objects from a power-of-two circular array pool (head/tail mask) and thread-local caches: no allocator lock or new/delete (`thread-local-slice-pool`)

- Category: `thread-sync-reduction`
- Bottleneck: `launch-overhead`, `lock-contention`
- Repositories: 1

Also known as: Reuse transfer-slice objects from a power-of-two circular array pool (head/tail mask) and thread-local caches — removes allocator locks and new/delete

## Cases

### [kvcache-ai/Mooncake](../../analyses/kvcache-ai__Mooncake.md)

- Evidence: [mooncake-transfer-engine/include/transport/rdma_transport/rdma_slice_pool.h · RdmaSlicePool::allocate](https://github.com/kvcache-ai/Mooncake/blob/b5e7c879815b694bc5862431e23d895c112516e0/mooncake-transfer-engine/include/transport/rdma_transport/rdma_slice_pool.h)
- Use in training: Host code that creates small objects every step (transfer requests, observation bundles) should use thread-local pools to remove allocation locks
- Pitfalls: Falls back to normal allocation above max capacity (65536)

```
static constexpr size_t kInitialCapacity = 4096;
Transport::Slice* allocate(Transport::ThreadLocalSliceCache* fallback = nullptr) {
    if (head_ != tail_) {
        const size_t mask = lazy_delete_slices_.size() - 1;
        Transport::Slice* slice = lazy_delete_slices_[tail_ & mask];
        ++tail_;
```

