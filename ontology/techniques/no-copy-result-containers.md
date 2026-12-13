# Extend result containers without copying via _copy=False (`no-copy-result-containers`)

- Category: `memory-layout`
- Bottleneck: `memory-roundtrip`
- Repositories: 1

Also known as: Extend result containers without copying using _copy=False

## Cases

### [nasa/progpy](../../analyses/nasa__progpy.md)

- Evidence: [src/progpy/predictors/monte_carlo.py · outputs.extend(z, _copy=False)](https://github.com/nasa/progpy/blob/69d625fff76f554f83b43f4f3cc55d6b59eb0f0f/src/progpy/predictors/monte_carlo.py)
- Use in training: Remove defensive copies when accumulating rollout buffers.

