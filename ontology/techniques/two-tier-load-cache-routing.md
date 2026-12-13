# Route to the least-loaded worker when load imbalance exceeds both absolute and relative thresholds (`two-tier-load-cache-routing`)

- Category: `scheduling-batching`
- Bottleneck: `gpu-idle`, `load-imbalance`, `tail-latency`
- Repositories: 1

Also known as: If load imbalance exceeds both absolute and relative thresholds pick least-loaded worker; else least-loaded worker with KV overlap (device + weighted host blocks) above threshold; else least-loaded

## Cases

### [ai-dynamo/dynamo](../../analyses/ai-dynamo__dynamo.md)

- Evidence: [lib/router/plugins/builtin/src/two_tier_cost_fn.rs · two-tier cost function](https://github.com/ai-dynamo/dynamo/blob/b10c3e55026c7ca0e0246884ca2b64573fae161c/lib/router/plugins/builtin/src/two_tier_cost_fn.rs)
- Use in training: Rule for rollout worker assignment that targets both cache reuse and avoiding GPU idle
- Pitfalls: Following only cache affinity piles load onto one worker and idles other GPUs; the load gate prevents that

```
//! 1. Load tier: if active-request spread exceeds `balance_abs_threshold` and the largest count
//!    exceeds `balance_rel_threshold` times the smallest, select the least-loaded worker.
//! 2. Cache tier: otherwise, if the largest *effective* KV overlap is strictly greater than
//!    `cache_threshold` of the request's block count, select the least-loaded worker holding that
```

