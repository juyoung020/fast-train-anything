# Cache batches in memory to measure the zero-loading-cost training speed (upper bound) first and judge optimization headroom (`cache-upper-bound-headspace`)

- Category: `diagnose`
- Bottleneck: `dataloader-stall`, `measurement-error`
- Repositories: 1

Also known as: Cache batches in memory to first measure training speed at zero loading cost (upper bound) and judge optimization headroom

## Cases

### [facebookresearch/spdl](../../analyses/facebookresearch__spdl.md)

- Evidence: [docs/source/optimization_guide/headspace_analysis.rst · headspace analysis](https://github.com/facebookresearch/spdl/blob/84fdf21ea03aa687436f824571b9555684502374/docs/source/optimization_guide/headspace_analysis.rst)
- Use in training: In RL too, run only training steps on a fixed observation batch to compute the upper bound of data/env improvements first

