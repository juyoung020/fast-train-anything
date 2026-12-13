# Expand only top_k branches by cumulative log-prob per depth, keep top total_tokens candidates, verify at once with a tree attention mask (`dynamic-draft-tree`)

- Category: `speculative-decoding`
- Bottleneck: `compute-bound`, `latency-bound`
- Repositories: 1

Also known as: At each depth expand only the top_k branches by cumulative log-probability, finally keep only the top total_tokens of all candidates and verify them at once with a tree attention mask

## Cases

### [SafeAILab/EAGLE](../../analyses/SafeAILab__EAGLE.md)

- Evidence: [eagle/model/cnets.py · Model.topK_genrate](https://github.com/SafeAILab/EAGLE/blob/cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b/eagle/model/cnets.py), [eagle/model/utils.py · tree_decoding, evaluate_posterior](https://github.com/SafeAILab/EAGLE/blob/cb7e0841fe0c206c6ed74a197ad5e2a1f13f5a2b/eagle/model/utils.py)
- Effect: claim: EAGLE-2 4x vs ordinary decoding, 1.4x vs EAGLE-1; source: README.md; conditions: Vicuna 13B
- Use in training: Put several candidate paths into one verification to raise expected accepted length - measure whether the effect shrinks in large-batch training-style rollouts
- Pitfalls: Accepted length is the max of the cumprod(posterior_mask) sum - only the single longest accepted path is adopted
- Pitfalls: total_tokens (default 63), depth (5) and top_k (8) must match the GPU's spare compute (gain diminishes with large batches)

```
cu_scores = topk_p + scores[:, None]
topk_cs = torch.topk(cu_scores.view(-1), top_k, dim=-1)
...
tree_mask = torch.cat((tree_mask[:, :, out_ids], self.tree_mask_init), dim=3)
...
top_scores = torch.topk(scores_list, total_tokens, dim=-1)
```

