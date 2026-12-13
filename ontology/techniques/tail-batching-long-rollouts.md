# Push prompts with long responses into a few 'long rounds' and balance other steps with short responses only (RollPacker) (`tail-batching-long-rollouts`)

- Category: `scheduling-batching`
- Bottleneck: `gpu-idle`, `load-imbalance`, `tail-latency`
- Repositories: 1

Also known as: Gather prompts likely to produce long responses into a few 'long rounds' and balance other steps with short responses only (RollPacker)

## Cases

### [alibaba/ROLL](../../analyses/alibaba__ROLL.md)

- Evidence: [https://arxiv.org/abs/2509.21009 · tail batching](https://arxiv.org/abs/2509.21009)
- Effect: claim: 2.03-2.56x vs veRL, up to 2.24x vs RLHFuse; source: https://arxiv.org/abs/2509.21009; conditions: up to 128 H800, Qwen2.5
- Use in training: Reduces rollout bubbles when synchronous RL must be kept.
- Pitfalls: Keeps synchronous on-policy but delays training on long-response prompts

