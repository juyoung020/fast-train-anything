# MoE RL: reuse expert routes and top-p/top-k masks from sampling in the training forward (`rl-keep-routing-and-sampling-mask`)

- Category: `optimizer-design`
- Bottleneck: `correctness-risk`, `numerical-drift`
- Repositories: 1

Also known as: In MoE RL, reuse the expert routing and top-p/top-k masks from sampling as is in the training forward, mask sequences with large negative advantage and large policy divergence, and use an importance-corrected unbiased KL estimate

## Cases

### [ref/deepseek](../../analyses/ref__deepseek.md)

- Evidence: [https://arxiv.org/abs/2512.02556 · GRPO stabilization (Keep Routing, Keep Sampling Mask, Off-Policy Sequence Masking)](https://arxiv.org/abs/2512.02556)
- Effect: claim: Stable even when post-RL compute exceeds 10% of pretraining; source: https://arxiv.org/abs/2512.02556; conditions: V3.2
- Use in training: Reduce off-policy error from rollout-engine and training-engine mismatch.

