# ray-project/ray (Ray Data executor) analysis

Commit d5ddf42d2454b176738348b1df578e07b4a57979 · relevance partial · scope: python/ray/data/_internal/execution, logical/rules

## Techniques
- **Backpressure (streaming-executor-backpressure)**: the ratio of queue buildup to downstream capacity, and a 0.5 threshold on object-store budget utilization.
- **Map fusion (operator-fusion-map-chain)**: consecutive maps become one task → removes intermediate serialization.
- **Rank-based operator selection (throughput-ranked-op-selection)**: among eligible operators, pick the one with the smallest rank to issue tasks.

## Use in training
Experience-queue backpressure in asynchronous RL, and fusion of preprocessing stages.

## Sources
- https://github.com/ray-project/ray/blob/d5ddf42d2454b176738348b1df578e07b4a57979/python/ray/data/_internal/execution/backpressure_policy/downstream_capacity_backpressure_policy.py
- https://github.com/ray-project/ray/blob/d5ddf42d2454b176738348b1df578e07b4a57979/python/ray/data/_internal/logical/rules/operator_fusion.py
- https://github.com/ray-project/ray/blob/d5ddf42d2454b176738348b1df578e07b4a57979/python/ray/data/_internal/execution/streaming_executor_state.py
