# Clip importance-sampling weights (stop-grad) instead of token updates so every token contributes gradient (`cispo-clip-is-weight`)

- Category: `optimizer-design`
- Bottleneck: `sample-efficiency`
- Repositories: 1

Also known as: Clip the importance weight (stop-grad) instead of the token update so every token contributes to the gradient

## Cases

### [ref/minimax](../../analyses/ref__minimax.md)

- Evidence: [https://arxiv.org/abs/2506.13585 · CISPO](https://arxiv.org/abs/2506.13585)
- Effect: claim: Reaches DAPO performance in 50% of the steps; source: https://arxiv.org/abs/2506.13585; conditions: Qwen2.5-32B AIME24
- Use in training: Prevents the problem of low-probability reflection tokens being clipped away.
- Pitfalls: No lower bound (large epsilon_low), adjust only epsilon_high

