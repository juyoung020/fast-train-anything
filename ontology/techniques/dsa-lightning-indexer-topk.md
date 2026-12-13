# FP8 indexer with few heads scores q·k after ReLU as a head-weighted sum, keeps only top-k (2048) keys per query for main attention (`dsa-lightning-indexer-topk`)

- Category: `attention-kernels`
- Bottleneck: `algorithmic-complexity`, `memory-bandwidth`
- Repositories: 1

Also known as: An FP8 indexer with few heads scores via ReLU(q.k) head-weighted sums and keeps only top-k (2048) keys per query for main attention — core attention O(L^2)→O(Lk)

## Cases

### [deepseek-ai/DeepSeek-V3.2-Exp](../../analyses/deepseek-ai__DeepSeek-V3.2-Exp.md)

- Evidence: [inference/model.py · Indexer.forward (index_topk=2048)](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/87e509a2e5a100d221c97df52c6e8be7835f0057/inference/model.py), [inference/kernel.py · fp8_index_kernel](https://github.com/deepseek-ai/DeepSeek-V3.2-Exp/blob/87e509a2e5a100d221c97df52c6e8be7835f0057/inference/kernel.py)
- Effect: claim: Bench parity with V3.1-Terminus (MMLU-Pro 85.0 vs 85.0); source: README.md; conditions: Same training setup
- Use in training: Make attention selectively sparse in long-context training/rollouts. Fit only the indexer first with a dense warmup (KL), then train sparse.
- Pitfalls: The indexer itself is still O(L^2) — made cheap via FP8 and few heads.
- Pitfalls: Gains vanish if the top-k kernel is slow (see DeepSelect).

```
T.gemm(k_smem, q_smem, logits, transpose_A=False, transpose_B=True, clear_accum=True)
for i_h, i3_n in T.Parallel(h, blk_n2):
    logits[i3_n, i_h] = T.max(logits[i3_n, i_h], 0) * q_s_frag[i_h]
T.reduce_sum(logits, logits_sum, dim=1)
```

