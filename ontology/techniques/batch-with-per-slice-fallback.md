# Bulk operation first; on failure retry per chunk and mark only the impossible chunks (`batch-with-per-slice-fallback`)

- Category: `divergence`
- Bottleneck: `correctness-risk`, `python-overhead`
- Repositories: 1

Also known as: Batched operation first, and on failure retry per piece and mark only the infeasible pieces

## Cases

### [the-dual-space/pysurrogate](../../analyses/the-dual-space__pysurrogate.md)

- Evidence: [src/pysurrogate/dace/fit.py · _cholesky_batch](https://github.com/the-dual-space/pysurrogate/blob/1c8b257b2b01f0a9cd473aa3d649cbbf04b49784/src/pysurrogate/dace/fit.py)
- Use in training: In a batched environment step, even if some entities diverge do not discard everything - reset only those entities with a mask.
- Pitfalls: The common case (all feasible) is fast and only failure takes the slow path - frequent failures cost double every time

```
try:
    return np.ones(R.shape[0], dtype=bool), np.linalg.cholesky(R)
except LinAlgError:
    feasible = np.zeros(R.shape[0], dtype=bool)
    for j in range(R.shape[0]): ...
```

