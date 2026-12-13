# Pre-search alpha tournaments and beta generations on the surrogate before true evaluation (`surrogate-assisted-infill`)

- Category: `surrogate-optimization`
- Bottleneck: `sample-efficiency`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Alpha-tournament and beta-generation look-ahead search on the surrogate before real evaluation

## Cases

### [the-dual-space/pysamoo](../../analyses/the-dual-space__pysamoo.md)

- Evidence: [src/pysamoo/algorithms/gpsaf.py · GPSAF._infill_alpha / _infill_beta](https://github.com/the-dual-space/pysamoo/blob/d7c839bcb592371398cf72693d09e2584099dda7/src/pysamoo/algorithms/gpsaf.py), [src/pysamoo/algorithms/psaf.py · PSAF._infill](https://github.com/the-dual-space/pysamoo/blob/d7c839bcb592371398cf72693d09e2584099dda7/src/pysamoo/algorithms/psaf.py)
- Effect: claim: GPSAF (NSGA2) about 6x and PSAF (GA) about 4x faster convergence than baseline (5 seeds); source: tests/test_performance.py; conditions: Small budget, ZDT1/Ackley
- Use in training: Before expensive training runs (HPO trials, sim evaluations), filter candidates with a surrogate to cut the number of real runs.
- Pitfalls: If surrogate confidence (r2) is low, the replacement probability is lowered only down to the rho_min floor - for PSAF this floor is the key to convergence (psaf.py comment)

```
# do the alpha phase based on the tournament selection based on the surrogate prediction
influenced = self._infill_alpha(influenced, error=error)
# continue running the algorithm for more generations if beta is "enabled"
trace = self._infill_beta()
```

