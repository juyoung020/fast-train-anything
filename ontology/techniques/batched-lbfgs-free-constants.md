# Fit free constants of candidate expressions with a few torch L-BFGS steps at ultra-low tolerance (`batched-lbfgs-free-constants`)

- Category: `gradient-based`
- Bottleneck: `iteration-count`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Fit a candidate expression's free constants with a few torch L-BFGS steps at ultra-low tolerance

## Cases

### [WassimTenachi/PhySO](../../analyses/WassimTenachi__PhySO.md)

- Evidence: [physo/physym/free_const.py · LBFGS_optimizer / DEFAULT_LBFGS_OPTI_ARGS](https://github.com/WassimTenachi/PhySO/blob/bfbfa88d5def09d3d0cd47f3e2252b5a25836721/physo/physym/free_const.py)
- Use in training: Truncate the inner optimization (constant fitting) to a fixed small number of steps to protect outer-search throughput.
- Pitfalls: The step cap (30) prevents wasting time on wrong expressions

```
DEFAULT_LBFGS_OPTI_ARGS = {
    'n_steps' : 30,
    'tol'     : 1e-10, # Most of SR search time will be spent on incorrect programs, so we can afford a very low tolerance
```

