# Defer choices that would leave a tail under half the minimum chunk, avoiding a tiny last chunk (model switch cost) (`tail-aware-chunk-gating`)

- Category: `scheduling-batching`
- Bottleneck: `gpu-idle`, `launch-overhead`
- Repositories: 1

Also known as: Defer selections that would leave a remaining tail smaller than half the minimum chunk, avoiding a small last chunk (model-switch cost)

## Cases

### [NVIDIA-NeMo/RL](../../analyses/NVIDIA-NeMo__RL.md)

- Evidence: [docs/design-docs/ppo-colocated-streaming.md · Tail-aware selection](https://github.com/NVIDIA-NeMo/RL/blob/8f1d9b8179da91c51474bf3703279e8e7821e5eb/docs/design-docs/ppo-colocated-streaming.md)
- Use in training: Reduce the chunk count in streaming to save policy/value model alternation overhead
- Pitfalls: If the minimum exceeds about 2/3 of the batch, it is effectively always one chunk

