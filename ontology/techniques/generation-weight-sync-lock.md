# Async mutex so generation and weight broadcast never overlap on the same engine (`generation-weight-sync-lock`)

- Category: `thread-sync-reduction`
- Bottleneck: `correctness-risk`, `lock-contention`
- Repositories: 1

Also known as: Async mutex so generation and weight broadcast do not overlap on the same engine

## Cases

### [OpenRLHF/OpenRLHF](../../analyses/OpenRLHF__OpenRLHF.md)

- Evidence: [openrlhf/trainer/ppo_trainer_async.py · VLLMLock](https://github.com/OpenRLHF/OpenRLHF/blob/83b31eca3a5cf17afb46263cb33d518f519cffb9/openrlhf/trainer/ppo_trainer_async.py)
- Use in training: Keep only the minimal synchronization point that preserves within-batch policy consistency
- Pitfalls: Only one lock per batch - no lock is used in partial rollout mode

```
Ensures generation and weight broadcast do not overlap on the same vLLM engines,
so every sample in a batch is generated with consistent weights.
if not self._partial_rollout:
    ray.get(self.vllm_lock.acquire.remote())
```

