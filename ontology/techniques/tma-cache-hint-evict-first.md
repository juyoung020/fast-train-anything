# TMA 1D bulk async copy (cp.async.bulk) + mbarrier completion + L2 cache hints (evict_first on load, evict_normal on store) (`tma-cache-hint-evict-first`)

- Category: `async-pipelining`
- Bottleneck: `cache-miss`, `instruction-throughput`, `memory-bandwidth`
- Repositories: 2

Also known as: TMA 1D bulk async copy (cp.async.bulk) + mbarrier completion + L2 cache hints (evict_first for loads, evict_normal for stores) / Use TMA EVICT_FIRST cache hint for read-once streams (KV) to avoid L2 pollution

## Cases

### [deepseek-ai/DeepEP](../../analyses/deepseek-ai__DeepEP.md)

- Evidence: [deep_ep/include/deep_ep/common/ptx.cuh · tma_load_1d / tma_store_1d / tma_store_reduce_add_f32](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/deep_ep/include/deep_ep/common/ptx.cuh)
- Use in training: Move large contiguous blocks like token/observation batches with one TMA instruction instead of per-thread loads; use evict_first for data not reused
- Pitfalls: fence.proxy.async.shared::cta required before TMA stores (tma_store_fence), Hopper or newer

```
// NOTES: normally, the loaded part will be evicted soon
"cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
// NOTES: normally, the stored part will be used soon
"cp.async.bulk.global.shared::cta.bulk_group.L2::cache_hint [%0], [%1], %2, %3;"
"cp.reduce.async.bulk.global.shared::cta.bulk_group.add.f32 [%0], [%1], %2;"
```

### [deepseek-ai/FlashMLA](../../analyses/deepseek-ai__FlashMLA.md)

- Evidence: [docs/20250422-new-kernel-deep-dive.md · Cache hints (CacheHintSm90::EVICT_FIRST)](https://github.com/deepseek-ai/FlashMLA/blob/98cea9223f942d0dac14e19a7151da860207d169/docs/20250422-new-kernel-deep-dive.md)
- Use in training: For large non-reused streams (replay buffer traversal) use evict-first to keep L2 space for reused data
- Pitfalls: Effect confirmed experimentally (doc); must not be used on reused data

