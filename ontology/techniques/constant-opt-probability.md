# Constant optimization (BFGS, 8 iters, 2 restarts) only with probability 0.14 instead of every iteration (`constant-opt-probability`)

- Category: `gradient-based`
- Bottleneck: `iteration-count`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Constant optimization (BFGS, 8 iterations, 2 restarts) only with probability 0.14 instead of every iteration

## Cases

### [astroautomata/PySR](../../analyses/astroautomata__PySR.md)

- Evidence: [pysr/sr.py · optimize_probability=0.14, optimizer_iterations=8, optimizer_nrestarts=2, optimizer_algorithm='BFGS'](https://github.com/astroautomata/PySR/blob/a306393b1888d72fefab6c44b8ba3246a7c8fa67/pysr/sr.py)
- Use in training: When mixing structure search with continuous parameter fine-tuning, run costly inner optimization stochastically and briefly.
- Pitfalls: Large ncycles_per_iteration makes constant optimization rare -> can also be injected as a mutation via weight_optimize

