# Split parallel loop iterations across cache-line-aligned sharded counters (up to 8); workers fetch_add blocks from their home shard, then move on (`sharded-atomic-loop-counter`)

- Category: `thread-sync-reduction`
- Bottleneck: `cache-miss`, `load-imbalance`, `lock-contention`
- Repositories: 1

Also known as: Split parallel-loop iterations into cache-line-aligned sharded counters (up to 8); a worker takes blocks from its home shard with fetch_add and moves to the next shard when exhausted

## Cases

### [microsoft/onnxruntime](../../analyses/microsoft__onnxruntime.md)

- Evidence: [onnxruntime/core/common/threadpool.cc · LoopCounterShard / LoopCounter::ClaimIterations / GetHomeShard](https://github.com/microsoft/onnxruntime/blob/f10bb94f27576067e79483470d63ffd8eaabc1df/onnxruntime/core/common/threadpool.cc)
- Use in training: When splitting N CPU environments across threads, use sharded counters + a home shard instead of one global atomic counter to eliminate contention and false sharing
- Pitfalls: The home shard is fixed by worker id - in consecutive loops the same thread takes the same iterations, giving cache locality (for back-to-back short loops like GRU)
- Pitfalls: fetch_add can run past the end, so compare again with _end after the claim

```
struct alignas(CACHE_LINE_BYTES) LoopCounterShard {
  ::std::atomic<uint64_t> _next{0};
  uint64_t _end{0};
};
uint64_t temp_start = _shards[my_shard]._next.fetch_add(block_size);
// Work in the current shard is exhausted, move to the next shard
```

