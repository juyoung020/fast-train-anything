# .L1::no_allocate cache hint on epilogue output stores (no L1 pollution from non-reused writes) (`l1-no-allocate-epilogue`)

- Category: `memory-layout`
- Bottleneck: `cache-miss`
- Repositories: 1

Also known as: .L1::no_allocate cache hint on epilogue output stores (avoids L1 pollution from writes with no reuse)

## Cases

### [gau-nernst/learn-cuda](../../analyses/gau-nernst__learn-cuda.md)

- Evidence: [02_matmul_sm100/README.md · v7c (`.L1::no_allocate` epilogue)](https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/02_matmul_sm100/README.md)
- Effect: claim: 1316 → 1326 TFLOPS; source: 02_matmul_sm100/README.md; conditions: B200 4096^3
- Use in training: Streaming cache hints for write-once, never-read outputs (log-probs, rollout buffer writes)

