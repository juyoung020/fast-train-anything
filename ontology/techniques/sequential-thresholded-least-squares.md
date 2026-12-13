# Ridge regression → zero small coefficients → refit remaining columns, stop when the support set is stable (`sequential-thresholded-least-squares`)

- Category: `algo-selection`
- Bottleneck: `algorithmic-complexity`, `iteration-count`
- Repositories: 1

Also known as: Ridge regression → zero small coefficients → refit on remaining columns; stop when support is unchanged

## Cases

### [dynamicslab/pysindy](../../analyses/dynamicslab__pysindy.md)

- Evidence: [pysindy/optimizers/stlsq.py · STLSQ._regress / STLSQ._no_change](https://github.com/dynamicslab/pysindy/blob/c4421fcec275c8f4cc5c1e93bebb961b212067ae/pysindy/optimizers/stlsq.py)
- Use in training: Identifying dynamics as sparse symbolic expressions makes surrogate env steps cost only a few terms.
- Pitfalls: On LinAlgWarning, alpha is auto-doubled for regularization (model changes silently)
- Pitfalls: Threshold is sensitive to column scale - normalize_columns recommended

```
coef = ridge_regression(x, y, self.alpha, **kw)
...
return all(bool(i) == bool(j) for i, j in zip(this_coef, last_coef))
```

