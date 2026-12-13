# Choose truncation rank automatically by singular value residual ratio (r<1) or fixed count (r>=1) (`energy-truncation-rank`)

- Category: `model-reduction`
- Bottleneck: `memory-capacity`
- Repositories: 1

Also known as: Automatically choose truncation rank by singular-value residual ratio (r<1) or fixed count (r>=1)

## Cases

### [ArnauMiro/pyLowOrder](../../analyses/ArnauMiro__pyLowOrder.md)

- Evidence: [pyLOM/POD/wrapper.py · truncate (N = int(r) if r >= 1 else compute_truncation_residual(S, r))](https://github.com/ArnauMiro/pyLowOrder/blob/613ffcfb78cf0661c4c8d73ae6b0d643d658a09c/pyLOM/POD/wrapper.py)
- Use in training: Truncating surrogate input dims by energy reduces model size and training time

