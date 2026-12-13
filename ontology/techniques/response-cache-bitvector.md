# Cache per-step repeated tensor negotiation results; ranks agree via bitwise AND of cache bits only (`response-cache-bitvector`)

- Category: `launch-sync`
- Bottleneck: `host-sync`, `latency-bound`
- Repositories: 1

Also known as: Cache negotiation results for tensors repeated every step; ranks agree via bitwise AND of cache bits only

## Cases

### [horovod/horovod](../../analyses/horovod__horovod.md)

- Evidence: [horovod/common/controller.cc · ComputeResponseList (CacheCoordinator, record_hit, CoordinateCacheAndState)](https://github.com/horovod/horovod/blob/369fe98d228e40c374e21a65fb2028e2a78bd0dc/horovod/common/controller.cc), [horovod/common/response_cache.h · ResponseCache](https://github.com/horovod/horovod/blob/369fe98d228e40c374e21a65fb2028e2a78bd0dc/horovod/common/response_cache.h)
- Use in training: If communication has the same shapes every step, negotiate metadata once and reuse (same idea as graph capture)
- Pitfalls: Barrier requests are never cached; stalled cached tensors are invalidated

```
auto cache_ = response_cache_.cached(message);
if (cache_ == ResponseCache::CacheState::HIT) {
  uint32_t cache_bit = response_cache_.peek_cache_bit(message);
  cache_coordinator.record_hit(cache_bit);
...
CoordinateCacheAndState(cache_coordinator);
```

