# RwLock with reader counts sharded 8 ways by thread index for read-every-request, write-rarely tables (`reader-sharded-rwlock`)

- Category: `thread-sync-reduction`
- Bottleneck: `cache-miss`, `lock-contention`
- Repositories: 1

Also known as: For read-every-request, rarely-written tables, RwLock with reader counts spread across 8 shards by thread index; removes all-cores-same-cache-line contention on reads, writes lock all shards

## Cases

### [ai-dynamo/dynamo](../../analyses/ai-dynamo__dynamo.md)

- Evidence: [lib/router/slot-tracker/src/sharded_lock.rs · ShardedRwLock](https://github.com/ai-dynamo/dynamo/blob/b10c3e55026c7ca0e0246884ca2b64573fae161c/lib/router/slot-tracker/src/sharded_lock.rs)
- Use in training: Apply to shared state such as policy version and worker list that every actor reads each step and only the learner occasionally writes
- Pitfalls: Write cost grows with shard count; only for rarely-written (topology change) cases

```
/// With a single reader
/// count, every read acquisition writes the same cache line from every core.
/// `ShardedLock` spreads readers across eight per-thread shards, chosen by
/// thread index rather than CPU, which reduces reader contention;
```

