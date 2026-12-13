# Always add (10+n)·eps diagonal jitter to stabilize Cholesky (`scaled-eps-jitter`)

- Category: `precision`
- Bottleneck: `ill-conditioning`, `numerical-drift`
- Repositories: 1

Also known as: Always add an (10+n)·eps diagonal jitter to stabilize Cholesky

## Cases

### [the-dual-space/pysurrogate](../../analyses/the-dual-space__pysurrogate.md)

- Evidence: [src/pysurrogate/dace/fit.py · fit](https://github.com/the-dual-space/pysurrogate/blob/1c8b257b2b01f0a9cd473aa3d649cbbf04b49784/src/pysurrogate/dace/fit.py)
- Use in training: When implementing GP-based HPO/surrogates, include jitter proportional to the sample count and a condition-number check.
- Pitfalls: If rcond(G)<1e-15 the regression basis is degenerate - check separately and raise

```
base = (10 + n_sample) * _EPS
R = R0 + np.eye(n_sample) * (base + noise)
```

