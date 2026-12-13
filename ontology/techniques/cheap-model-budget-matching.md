# Choose the algorithm by objective cost (cheap = random/hill climbing, expensive = SMBO, many iterations = forests) (`cheap-model-budget-matching`)

- Category: `algo-selection`
- Bottleneck: `algorithmic-complexity`, `wallclock-eval-cost`
- Repositories: 2

Also known as: Choose the algorithm by objective cost (cheap objective = random/hill climbing, expensive = SMBO, many iterations = forest) / Choose the surrogate type by budget (small budget = RBF, expensive evaluation = Kriging)

## Cases

### [gfo-project/Gradient-Free-Optimizers](../../analyses/gfo-project__Gradient-Free-Optimizers.md)

- Evidence: [docs/source/troubleshooting/performance.rst · Choose a Faster Algorithm / Scale SMBO for Many Iterations](https://github.com/gfo-project/Gradient-Free-Optimizers/blob/a34e2f106f1a1709652951c9b3a55af3d7b880cc/docs/source/troubleshooting/performance.rst)
- Use in training: In HPO, use simple search when per-trial cost < optimizer overhead, otherwise SMBO; with 100+ trials use a tree surrogate instead of a GP.

```
5. BayesianOptimizer - High overhead (GP training is O(n³))
For cheap objective functions (< 0.01s), use simple algorithms
For 100+ iterations ... ForestOptimizer ... Scales better than Bayesian
```

### [the-dual-space/pysamoo](../../analyses/the-dual-space__pysamoo.md)

- Evidence: [docs/PERFORMANCE.md · 4. Speed-up levers](https://github.com/the-dual-space/pysamoo/blob/d7c839bcb592371398cf72693d09e2584099dda7/docs/PERFORMANCE.md)
- Effect: claim: RBF is about 6x (PERFORMANCE.md) to 15x (BENCHMARKING.md) faster than Kriging; source: docs/BENCHMARKING.md; conditions: ZDT1 200 evals
- Use in training: Choose surrogate complexity by comparing the cost of one real evaluation with the surrogate-fit cost.
- Pitfalls: Accuracy loss (IGD 0.04 -> 0.28)

```
Rule of thumb: match the surrogate to the budget. Tiny budgets → RBF or a single Kriging
config.
```

