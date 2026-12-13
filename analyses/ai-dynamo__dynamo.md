# ai-dynamo/dynamo — distributed inference orchestration (router and indexer)

The reference commit is b10c3e55026c7ca0e0246884ca2b64573fae161c, relevance is partial. vLLM, SGLang and TRT-LLM engines sit on a Rust core. This analysis covered only the **structures that reduce routing and synchronization** that can carry over to training speed.

## Structure (range read)
- `lib/router/kv-indexer/src/radix_tree.rs`
  - Global KV-block radix tree. The node type is `Rc<RefCell>`, and hashes use FxHashMap.
  - A per-worker lookup from `ExternalSequenceBlockHash` straight to the node is kept, so events are applied in O(1).
- `lib/router/kv-indexer/src/branch_sharded.rs`
  - Only a shallow routing tree is shared, and deep branches are handed to `ThreadPoolIndexer` shards through anchors.
  - A remote shard `VeloShardClient` can be attached through the same interface.
- `lib/router/slot-tracker/src/sharded_lock.rs`: leader-sharded RwLock.
- `lib/router/plugins/builtin/src/two_tier_cost_fn.rs`: worker selection that looks at load and cache in two stages. A port of the `cache_aware` policy of sgl-router.

## Key techniques
1. **Global prefix index based on KV events**
   - Each time a worker stores or deletes a block it sends an event, and the router applies it to the tree.
   - When a request arrives, the router descends the tree along the block-hash sequence and counts overlapping blocks per worker.
   - When only one candidate worker remains, it exits early (`early_exit && active.len()==1`) and stops the search.
2. **Branch sharding**
   - Nodes are owned by a single thread (`Rc`), so parallelism is achieved by splitting the tree into shards rather than with locks.
   - One thread handles each shard in an actor structure, so there is no lock contention.
3. **Leader-sharded RwLock**
   - A normal RwLock makes all cores write to one reader-count cache line on every read.
   - To avoid this, readers are spread over 8 shards by thread index.
   - Writes occur only when the topology changes, and then all shards are locked.
4. **Two-stage selection rule**
   - Load takes priority only when the load imbalance exceeds **both** the absolute and relative thresholds.
   - Otherwise, the request goes to the least-loaded worker among those whose effective overlap (device blocks + host blocks × weight) exceeds the threshold.
   - Following cache affinity alone piles requests onto one GPU while the other GPUs idle; this rule prevents that.
5. **Prefill/decode separation**: reuses the existing id. KV is transferred with NIXL.

## Training application
- In large-scale RL rollouts (GRPO group sampling), sending requests with the same prompt prefix to the same inference worker raises the prefill reuse rate. A load gate prevents GPU idle in this case.
- For shared state read by dozens of actors every step (policy version, worker list), a leader-sharded lock removes cache-line ping-pong.
- For a shared index, it is better to split the key space into shards handled by single owners than to use one big lock.

## Verification and measurement
- `lib/bench/kv_router` has a router microbenchmark (open-loop replay, fixed lane clock).
- Effect numbers were not checked directly (effect: null).
- KVBM and the NIXL kernels were not read.
