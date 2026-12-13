# Router maintains a global radix tree (block hash chains) from worker KV store/evict events and computes per-worker prefix-overlap blocks per request (`kv-event-global-radix-index`)

- Category: `scheduling-batching`
- Bottleneck: `algorithmic-complexity`, `kv-cache-memory`, `preprocessing-cost`
- Repositories: 1

Also known as: Router maintains a global radix tree (block-hash chains) from KV block store/remove events sent by workers, computes per-worker prefix-overlap block count per request, exits early when only one worker remains

## Cases

### [ai-dynamo/dynamo](../../analyses/ai-dynamo__dynamo.md)

- Evidence: [lib/router/kv-indexer/src/radix_tree.rs · RadixTree::find_match_details_observing](https://github.com/ai-dynamo/dynamo/blob/b10c3e55026c7ca0e0246884ca2b64573fae161c/lib/router/kv-indexer/src/radix_tree.rs)
- Use in training: Route requests sharing a prompt prefix to the same rollout worker to cut prefill recomputation (GRPO group-sampling routing)
- Pitfalls: Nodes are single-thread-owned Rc<RefCell>; parallelism comes from splitting the tree into shards (below)

```
if active.is_empty()
    || edge_match_len < node.state.edge.len()
    || matched_depth == sequence.len()
    || (early_exit && active.len() == 1)
{
    break;
}
```

