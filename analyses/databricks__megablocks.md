# databricks/megablocks

- URL: https://github.com/databricks/megablocks
- commit: `952db33d6eac334d22c61e47a0d5d41446298784`
- relevance: core

## Overview

Reformulates dropless MoE (dMoE) as 128-block sparse matrix multiplication, eliminating capacity_factor and token dropping. cub histogram and sort, block-padded gather/scatter Triton kernels, and a grouped GEMM path.

## Speed claims

| Citation | Hardware | Scale | Value |
|---|---|---|---|
| MegaBlocks dMoEs outperform MoEs trained with Tutel by up to 40% | unknown | Versus Tutel's highest capacity_factor | 1.4 x speedup |

## Techniques

### block-sparse-dropless-moe — round up (round_up) per-expert token counts to a multiple of 128 to build a block-diagonal sparse topology and process all experts with one block-sparse GEMM

- Category `sparsity`, Bottleneck load-imbalance, tensor-core-underuse
- Evidence: [megablocks/layers/dmoe.py · topology / indices_and_padded_bins (blocking=128)](https://github.com/databricks/megablocks/blob/952db33d6eac334d22c61e47a0d5d41446298784/megablocks/layers/dmoe.py)
- Evidence: [csrc/histogram.h · cub::DeviceHistogram::HistogramEven](https://github.com/databricks/megablocks/blob/952db33d6eac334d22c61e47a0d5d41446298784/csrc/histogram.h)

```
padded_tokens_per_expert = ops.round_up(tokens_per_expert, self.blocking)
block_rows = padded_tokens // self.blocking
```
- Effect: up to 40% over Tutel, up to 2.4x over dense (paper arxiv 2211.15841)
- Pitfalls: ffn_hidden_size must be a multiple of 128
- Use in training: absorbs load imbalance in MoE with no token dropping or padding.

### fused-moe-grouped-gemm-permute — gather sorted tokens into expert segments with Triton _padded_copy (autotune BLOCK_X 64~256) and run a grouped GEMM

- Category `kernel-fusion`, Bottleneck memory-roundtrip
- Evidence: [megablocks/backend/kernels.py · _padded_copy](https://github.com/databricks/megablocks/blob/952db33d6eac334d22c61e47a0d5d41446298784/megablocks/backend/kernels.py)
- Use in training: do permute/unpermute in one kernel.

## Measurement method

- Per-operation timing with ops/*_benchmark.py

## Notes

- The repository is archived.
