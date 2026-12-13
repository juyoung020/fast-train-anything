# Round per-expert token counts up to multiples of 128 to build a block-diagonal sparse topology and run all experts in one block-sparse GEMM (`block-sparse-dropless-moe`)

- Category: `sparsity`
- Bottleneck: `load-imbalance`, `tensor-core-underuse`
- Repositories: 1

Also known as: Round per-expert token counts up to multiples of 128 to build a block-diagonal sparse topology and process all experts with one block-sparse GEMM

## Cases

### [databricks/megablocks](../../analyses/databricks__megablocks.md)

- Evidence: [megablocks/layers/dmoe.py · topology / indices_and_padded_bins (blocking=128)](https://github.com/databricks/megablocks/blob/952db33d6eac334d22c61e47a0d5d41446298784/megablocks/layers/dmoe.py), [csrc/histogram.h · cub::DeviceHistogram::HistogramEven](https://github.com/databricks/megablocks/blob/952db33d6eac334d22c61e47a0d5d41446298784/csrc/histogram.h)
- Effect: claim: Up to 40% vs Tutel, up to 2.4x vs dense; source: README.md; conditions: Paper arxiv 2211.15841
- Use in training: Absorb load imbalance in MoE without token dropping or padding.
- Pitfalls: ffn_hidden_size must be a multiple of 128

```
padded_tokens_per_expert = ops.round_up(tokens_per_expert, self.blocking)
block_rows = padded_tokens // self.blocking
```

