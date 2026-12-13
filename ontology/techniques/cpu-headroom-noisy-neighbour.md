# Keep data-loading CPU utilization under 40%; a busy CPU delays GPU kernel launches and slows training (`cpu-headroom-noisy-neighbour`)

- Category: `diagnose`
- Bottleneck: `gpu-idle`, `launch-overhead`, `thread-oversubscription`
- Repositories: 1

Also known as: Keep data loading CPU utilization at or below 40% — a busy CPU delays GPU kernel launches and slows training

## Cases

### [facebookresearch/spdl](../../analyses/facebookresearch__spdl.md)

- Evidence: [docs/source/optimization_guide/noisy_neighbour.rst · Noisy Neighbour](https://github.com/facebookresearch/spdl/blob/84fdf21ea03aa687436f824571b9555684502374/docs/source/optimization_guide/noisy_neighbour.rst)
- Use in training: Do not scale env/loader workers to the core count; leave CPU headroom for the training process's kernel launches

```
This turned out to be an anti-pattern.
We now recommend keeping CPU utilization at a maximum of 40% for efficient training.
```

