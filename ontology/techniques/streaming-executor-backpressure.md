# Backpressure halts upstream task issue based on inter-stage queue backlog / downstream capacity ratio and object store budget (`streaming-executor-backpressure`)

- Category: `scheduling-batching`
- Bottleneck: `dataloader-stall`, `load-imbalance`, `memory-capacity`
- Repositories: 1

Also known as: Backpressure that stops upstream task issuance based on inter-stage queue backlog / downstream capacity ratio and the object-store budget

## Cases

### [ray-project/ray](../../analyses/ray-project__ray.md)

- Evidence: [python/ray/data/_internal/execution/backpressure_policy/downstream_capacity_backpressure_policy.py · DownstreamCapacityBackpressurePolicy](https://github.com/ray-project/ray/blob/d5ddf42d2454b176738348b1df578e07b4a57979/python/ray/data/_internal/execution/backpressure_policy/downstream_capacity_backpressure_policy.py), [python/ray/data/_internal/execution/backpressure_policy/resource_budget_backpressure_policy.py · ResourceBudgetBackpressurePolicy](https://github.com/ray-project/ray/blob/d5ddf42d2454b176738348b1df578e07b4a57979/python/ray/data/_internal/execution/backpressure_policy/resource_budget_backpressure_policy.py)
- Use in training: In an asynchronous actor-learner structure, stop actor collection when the experience queue exceeds a multiple of the learner's processing rate
- Pitfalls: Without backpressure a fast upstream (read) fills the object store and causes disk spill

```
"""To backpressure a given operator, use queue size build up / downstream capacity ratio.
This ratio represents the upper limit of buffering in object store between pipeline stages
to optimize for throughput."""
OBJECT_STORE_BUDGET_UTIL_THRESHOLD = env_float(..., 0.5)
```

