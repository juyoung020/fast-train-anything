# Constant optimization from the original value once plus several random restarts, keep the best score (`multistart-constant-fit`)

- Category: `gradient-based`
- Bottleneck: `ill-conditioning`, `iteration-count`
- Repositories: 1

Also known as: Constant optimization with the original value once + several random restarts, adopting the best score

## Cases

### [nasa/pysips](../../analyses/nasa__pysips.md)

- Evidence: [pysips/laplace_nmll.py · LaplaceNmll.__call__](https://github.com/nasa/pysips/blob/6fb2fc66ba03c791b3aae12076f4a7efcd087a46/pysips/laplace_nmll.py)
- Use in training: In non-convex parameter fitting (system identification, reward models), lower local-minimum risk with one warm start + a few random restarts.
- Pitfalls: The first attempt is the current constants (warm start), so with restarts 1 it is a pure warm start, and restart cost grows linearly

```
expr.fit(self._x, self._y)
best_nmll = expr.score(self._x, self._y, kind="laplace_nmll")
for _ in range(self._opt_restarts - 1):
    expr.constants = tuple(np.random.uniform(lo, hi, size=n_consts))
    expr.fit(...)
```

