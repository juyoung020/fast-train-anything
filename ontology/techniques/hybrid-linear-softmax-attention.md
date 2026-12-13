# One softmax layer per 7 lightning (linear) attention layers (1/8), intra-block left-product and inter-block KV-state right-product (`hybrid-linear-softmax-attention`)

- Category: `attention-kernels`
- Bottleneck: `algorithmic-complexity`, `kv-cache-memory`
- Repositories: 1

Also known as: One softmax layer per 7 lightning (linear) attention layers (1/8), left-product within blocks and right-product of the KV state across blocks

## Cases

### [ref/minimax](../../analyses/ref__minimax.md)

- Evidence: [https://arxiv.org/abs/2501.08313 · Lightning Attention](https://arxiv.org/abs/2501.08313)
- Effect: claim: At 100K generation about 25% of DeepSeek-R1 FLOPs, under 50% at 64K; source: https://arxiv.org/abs/2506.13585; conditions: M1
- Use in training: Reduces long-context RL rollout and training cost (M1 RL 512 H800 3 weeks, $535k).

