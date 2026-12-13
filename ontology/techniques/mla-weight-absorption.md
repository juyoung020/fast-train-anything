# In MLA inference, absorb wkv_b into the query side (q_nope) and output side so the KV cache stays the compressed latent (`mla-weight-absorption`)

- Category: `kv-cache`
- Bottleneck: `kv-cache-memory`, `memory-bandwidth`
- Repositories: 1

Also known as: In MLA inference, absorb wkv_b into the query side (q_nope) and the output side so the KV cache stores only the compressed latent (kv_lora_rank) + RoPE part and attention is computed in latent space

## Cases

### [deepseek-ai/DeepSeek-V3](../../analyses/deepseek-ai__DeepSeek-V3.md)

- Evidence: [inference/model.py · MLA.forward (attn_impl == 'absorb')](https://github.com/deepseek-ai/DeepSeek-V3/blob/9b4e9788e4a3a731f7567338ed15d3ec549ce03b/inference/model.py)
- Effect: claim: KV cache 70.272 KB per token (1/4.66 of Qwen-2.5 72B); source: https://arxiv.org/abs/2505.09343; conditions: BF16
- Use in training: When inference (rollout) memory bandwidth is the bottleneck, cache low-rank KV and absorb the up-projection into the query.
- Pitfalls: Wins for decode; for long prefill naive may use fewer FLOPs.

```
q_nope = torch.einsum("bshd,hdc->bshc", q_nope, wkv_b[:, :self.qk_nope_head_dim])
scores = (torch.einsum("bshc,btc->bsht", q_nope, self.kv_cache[:bsz, :end_pos]) +
          torch.einsum("bshr,btr->bsht", q_pe, self.pe_cache[:bsz, :end_pos])) * self.softmax_scale
```

