# Parallelization decorator using ray remote functions when available, falling back to direct calls (`optional-ray-remote-decorator`)

- Category: `cpu-parallel`
- Bottleneck: `developer-time`
- Repositories: 1

Also known as: Parallelization decorator that uses ray remote functions if ray is present, else falls back to direct calls

## Cases

### [idaholab/raven](../../analyses/idaholab__raven.md)

- Evidence: [ravenframework/Decorators/Parallelization.py · Parallel.__call__](https://github.com/idaholab/raven/blob/804e722fac09b51c475a70884aad38560f40675f/ravenframework/Decorators/Parallelization.py)
- Use in training: Use the same eval function for local debugging and cluster distribution without code changes.

