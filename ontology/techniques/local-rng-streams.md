# Local generator per call instead of global RNG (`local-rng-streams`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: A local generator per call instead of a global RNG

## Cases

### [the-dual-space/pysurrogate](../../analyses/the-dual-space__pysurrogate.md)

- Evidence: [src/pysurrogate/core/partitioning.py · Partitioning.do](https://github.com/the-dual-space/pysurrogate/blob/1c8b257b2b01f0a9cd473aa3d649cbbf04b49784/src/pysurrogate/core/partitioning.py)
- Use in training: Give each parallel environment and evaluation worker an independent seed stream for reproducibility and no interference.

```
Using local generators (never the module globals) keeps partitioning from perturbing any other code's
RNG state and lets concurrent partitionings run without interfering.
```

