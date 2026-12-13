# Multipack: concatenate sequences into one row and pass boundaries to FA via cu_seqlens (4D mask without FA) (`bfd-sequence-packing`)

- Category: `data-pipeline`
- Bottleneck: `activation-memory`, `compute-bound`
- Repositories: 2

Also known as: Best-Fit Decreasing bin packing of multiple sequences into one row (split on overflow) / Multipack - concatenate multiple sequences in one row and pass boundaries to FA via cu_seqlens (4D mask without FA)

## Cases

### [axolotl-ai-cloud/axolotl](../../analyses/axolotl-ai-cloud__axolotl.md)

- Evidence: [docs/multipack.qmd · Visualization of Multipack with Flash Attention](https://github.com/axolotl-ai-cloud/axolotl/blob/7ac782c813ce9c17f1e30ed8bf9a4864ebbf1ee7/docs/multipack.qmd)
- Use in training: Build batches with the same token count but no padding (effective bsz 1)
- Pitfalls: Packing with 4D masks without FA has low efficiency due to context-length limits

```
cu_seqlens:
[[ 0, 11, 17, 24, 28, 36, 41 44, 48, 51, 55, 60, 64]]
```

### [huggingface/trl](../../analyses/huggingface__trl.md)

- Evidence: [docs/source/reducing_memory_usage.md · Packing (bfd, bfd_split, wrapped)](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/docs/source/reducing_memory_usage.md), [trl/data_utils.py · pack_dataset](https://github.com/huggingface/trl/blob/ac4d8de895a5435b3ca39c9a4850bf518d1d3eae/trl/data_utils.py)
- Use in training: Fill max_length rows with variable-length sequences to eliminate padding compute
- Pitfalls: wrapped (concat then cut) minimizes padding but breaks example continuity and hurts quality (citing Qwen3-Coder-Next report)
- Pitfalls: Only FlashAttention-style kernels (varlen cu_seqlens) avoid cross-sample attention leakage

