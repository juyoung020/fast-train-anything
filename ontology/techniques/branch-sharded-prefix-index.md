# Share only a shallow routing prefix tree; deep branches go by anchor to thread-pool (or remote) shards, each single-owner, updated and queried lock-free (`branch-sharded-prefix-index`)

- Category: `thread-sync-reduction`
- Bottleneck: `lock-contention`, `preprocessing-cost`, `thread-oversubscription`
- Repositories: 1

Also known as: Share only a shallow routing prefix tree; deep branches are anchored into thread-pool (or remote) shards, each single-owned and updated/queried lock-free

## Cases

### [ai-dynamo/dynamo](../../analyses/ai-dynamo__dynamo.md)

- Evidence: [lib/router/kv-indexer/src/branch_sharded.rs · BranchShardedIndexer, anchor_for_parent](https://github.com/ai-dynamo/dynamo/blob/b10c3e55026c7ca0e0246884ca2b64573fae161c/lib/router/kv-indexer/src/branch_sharded.rs)
- Use in training: Instead of guarding a shared structure with one big lock, shard the key space and let one thread own each shard (actor model)
- Pitfalls: Anchor dedup map (worker_anchor_index, DashMap) is the single source of truth; beware missed cleanup on worker removal

```
//! [`BranchShardedIndexer`] owns a bounded routing prefix tree.  It can answer
//! shallow drained reads and route depth-boundary suffixes through explicit
//! backend anchors, while keeping the public branch-sharded indexer API.
```

