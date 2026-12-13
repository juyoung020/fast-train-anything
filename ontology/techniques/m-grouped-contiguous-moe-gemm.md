# Group MoE expert GEMMs along M only (N, K fixed) with tokens concatenated block-aligned in a contiguous/masked layout (`m-grouped-contiguous-moe-gemm`)

- Category: `scheduling-batching`
- Bottleneck: `launch-overhead`, `load-imbalance`
- Repositories: 1

Also known as: Group MoE expert GEMMs along M only (fixed N, K), with contiguous/masked layouts concatenating tokens aligned to block size

## Cases

### [deepseek-ai/DeepGEMM](../../analyses/deepseek-ai__DeepGEMM.md)

- Evidence: [README.md · Grouped GEMMs (contiguous layout)](https://github.com/deepseek-ai/DeepGEMM/blob/09e7d8e7edfb12b84042526bff814844b2c1dbbf/README.md)
- Use in training: Bundle several small policies (ensembles, multitask heads) with the same N, K into one kernel
- Pitfalls: Each expert segment must be aligned to the M block size (get_mk_alignment_for_contiguous_layout)

