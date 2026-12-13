# Sample G (64) answers per question, use group-normalized advantage (r-mean)/std, drop the critic (`grpo-group-baseline`)

- Category: `optimizer-design`
- Bottleneck: `memory-capacity`, `sample-efficiency`
- Repositories: 1

Also known as: Sample G (64) answers per question and use a relative advantage with rewards normalized by (r-mean)/std, removing the value network (critic); KL goes in the loss with an unbiased estimator, not in the reward

## Cases

### [ref/deepseek](../../analyses/ref__deepseek.md)

- Evidence: [https://arxiv.org/abs/2402.03300 · 4.1 Group Relative Policy Optimization](https://arxiv.org/abs/2402.03300)
- Use in training: Remove critic memory and training in LLM and other multi-sample-capable RL.
- Pitfalls: beta=0.04, lr 1e-6, max 1024 tokens, batch 1024 - one update per exploration.

