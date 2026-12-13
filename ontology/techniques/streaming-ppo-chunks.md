# Run value forward, policy forward, GAE, and policy backward per finished rollout chunk, one optimizer step at the end (`streaming-ppo-chunks`)

- Category: `async-pipelining`
- Bottleneck: `gpu-idle`, `tail-latency`
- Repositories: 1

Also known as: Run value forward, policy forward, GAE and policy backward starting from completed rollout group chunks, with a single optimizer step at the end

## Cases

### [NVIDIA-NeMo/RL](../../analyses/NVIDIA-NeMo__RL.md)

- Evidence: [docs/design-docs/ppo-colocated-streaming.md · Update lifecycle / Tail-aware selection (min_groups_for_streaming_train)](https://github.com/NVIDIA-NeMo/RL/blob/8f1d9b8179da91c51474bf3703279e8e7821e5eb/docs/design-docs/ppo-colocated-streaming.md)
- Use in training: While waiting for the rollout tail, run forward/backward early on finished samples to reduce training-GPU idle time
- Pitfalls: Per-chunk advantage normalization changes values depending on chunk boundaries, so normalize_advantages=false is required
- Pitfalls: Keep policy gradients on the GPU and offload only parameters and optimizer state -> lower value-inference batch memory
- Pitfalls: The gradient-normalization denominator is the valid token count of the whole step
- Pitfalls: Check the actual chunk count in the log (train_pump ... chunk) - clean exit alone does not show whether streaming happened

```
async_rl:
  min_groups_for_streaming_train: 32
For batch 128 and minimum 32, selecting 88 then 32 would leave 8. The gate waits for the remaining 40,
producing 88 + 40 instead of 88 + 32 + 8.
```

