# Find the bottleneck stage from inter-stage queue occupancy/wait stats (full queue: downstream bottleneck; empty: upstream) (`queue-stats-bottleneck-locate`)

- Category: `diagnose`
- Bottleneck: `dataloader-stall`, `measurement-error`
- Repositories: 1

Also known as: Find the bottleneck stage from inter-stage queue occupancy and wait-time stats (full queue means downstream bottleneck, empty means upstream)

## Cases

### [facebookresearch/spdl](../../analyses/facebookresearch__spdl.md)

- Evidence: [docs/source/optimization_guide/stats.rst · queue stats / task stats](https://github.com/facebookresearch/spdl/blob/84fdf21ea03aa687436f824571b9555684502374/docs/source/optimization_guide/stats.rst)
- Use in training: Log queue lengths between collection, preprocessing and training stages to decide which side to scale

