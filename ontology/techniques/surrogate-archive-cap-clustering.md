# Cap the archive to n_max_doe points via LHS-centered clustering to avoid O(n³) surrogate fits (`surrogate-archive-cap-clustering`)

- Category: `surrogate-optimization`
- Bottleneck: `algorithmic-complexity`, `wallclock-eval-cost`
- Repositories: 1

Also known as: To avoid O(n^3) surrogate fits, use only n_max_doe archive points from LHS-centered clusters

## Cases

### [the-dual-space/pysamoo](../../analyses/the-dual-space__pysamoo.md)

- Evidence: [src/pysamoo/algorithms/gpsaf.py · GPSAF._doe](https://github.com/the-dual-space/pysamoo/blob/d7c839bcb592371398cf72693d09e2584099dda7/src/pysamoo/algorithms/gpsaf.py)
- Effect: claim: Doubling the archive -> ~8x fit cost (O(n^3)) is capped as an upper bound; source: docs/PERFORMANCE.md; conditions: Kriging
- Use in training: When GP-based HPO runs long, cap the observation count with cluster representatives + the current best to fix per-iteration cost.
- Pitfalls: A bug where the run's Generator was not passed to LHS so it was unreproducible only after exceeding n_max_doe (comment)

```
if len(doe) > n_max_doe:
    center = LHS().do(self.problem, n_max_doe, random_state=self.random_state).get("X")
    A = cdist(doe.get("X"), center).argmin(axis=1)
    ... s = self.random_state.choice(c)
    doe = Population.merge(doe, self.algorithm.pop)  # always include the current population and optimum
```

