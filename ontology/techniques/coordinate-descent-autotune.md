# Start from the best heuristic config, step block size, warps, and stages one axis at a time, move only on ≥0.1% speedup (`coordinate-descent-autotune`)

- Category: `autotuning`
- Bottleneck: `developer-time`, `low-occupancy`
- Repositories: 1

Also known as: Start from the best heuristic configuration and move to a neighbor value one axis at a time (block size, warps, stages), moving only when at least 0.1% faster

## Cases

### [pytorch/pytorch](../../analyses/pytorch__pytorch.md)

- Evidence: [torch/_inductor/runtime/coordinate_descent_tuner.py · CoordescTuner.get_neighbour_values / has_improvement](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/runtime/coordinate_descent_tuner.py), [torch/_inductor/runtime/triton_heuristics.py · CachingAutotuner.coordinate_descent_tuning](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/runtime/triton_heuristics.py)
- Use in training: When tuning hand-written kernels, cut measurement count with a heuristic start point + coordinate descent instead of an exhaustive grid
- Pitfalls: Gets stuck in local optima - widen with search_radius
- Pitfalls: If ties count as improvements it cycles endlessly among cached configs (negative-baseline handling comment)

```
def has_improvement(baseline, test):
    threshold = 0.001  # 0.1%
    factor = (1 - threshold) if baseline >= 0 else (1 + threshold)
```

