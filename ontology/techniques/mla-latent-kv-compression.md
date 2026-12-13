# Cache K/V compressed into low-rank latent vectors with RoPE in a separate small dimension (Multi-head Latent Attention) (`mla-latent-kv-compression`)

- Category: `kv-cache`
- Bottleneck: `kv-cache-memory`, `memory-bandwidth`
- Repositories: 1

Also known as: Compress K/V into low-rank latent vectors for caching, with RoPE in a separate small dimension (Multi-head Latent Attention)

## Cases

### [deepseek-ai/DeepSeek-V2](../../analyses/deepseek-ai__DeepSeek-V2.md)

- Evidence: [README.md · MLA](https://github.com/deepseek-ai/DeepSeek-V2/blob/ec98ee3cbffc32104cd55dba8af884b3d772602a/README.md), [https://arxiv.org/abs/2405.04434 · Multi-head Latent Attention](https://arxiv.org/abs/2405.04434)
- Effect: claim: 93.3% smaller KV cache, 5.76x throughput; source: README.md; conditions: vs 67B
- Use in training: Reduce KV memory for long rollout generation to enlarge batches.

