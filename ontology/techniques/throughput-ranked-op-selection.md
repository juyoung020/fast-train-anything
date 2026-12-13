# Among operators passing resource and backpressure checks, pick the next to launch by a ranking function (`throughput-ranked-op-selection`)

- Category: `scheduling-batching`
- Bottleneck: `gpu-idle`, `load-imbalance`
- Repositories: 1

Also known as: Among operators that pass resource and backpressure conditions, choose the next operator to launch a task by a ranking function

## Cases

### [ray-project/ray](../../analyses/ray-project__ray.md)

- Evidence: [python/ray/data/_internal/execution/streaming_executor_state.py · select_operator_to_run](https://github.com/ray-project/ray/blob/d5ddf42d2454b176738348b1df578e07b4a57979/python/ray/data/_internal/execution/streaming_executor_state.py)
- Use in training: Decide resource allocation across stages (collection, preprocessing, training) from real-time queue state instead of fixed ratios

