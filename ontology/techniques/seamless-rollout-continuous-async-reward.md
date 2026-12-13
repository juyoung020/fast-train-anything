# Continuous rollout + async reward computation + early stop removes GPU idle in dynamic sampling (`seamless-rollout-continuous-async-reward`)

- Category: `async-pipelining`
- Bottleneck: `gpu-idle`, `tail-latency`
- Repositories: 1

Also known as: Continuous rollout + asynchronous reward computation + early termination to remove GPU idle in dynamic sampling

## Cases

### [ref/xiaomi](../../analyses/ref__xiaomi.md)

- Evidence: [https://arxiv.org/abs/2505.07608 · Seamless Rollout Engine](https://arxiv.org/abs/2505.07608)
- Effect: claim: Training 2.29x, rollout 2.61x, validation 1.96x, GPU idle 69.3% -> 27.7%; source: https://arxiv.org/abs/2505.07608; conditions: 256 H20
- Use in training: Reduce idle in GRPO dynamic sampling.

