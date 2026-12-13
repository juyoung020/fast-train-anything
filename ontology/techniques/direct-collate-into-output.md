# Collate via torch.stack/cat(out=) into preallocated buffers in a shared-memory arena (no intermediate batch copy) (`direct-collate-into-output`)

- Category: `memory-layout`
- Bottleneck: `memory-roundtrip`, `serialization`
- Repositories: 1

Also known as: Write collate output directly into preallocated buffers in a shared-memory arena via torch.stack/cat(out=) (removes intermediate batch copy)

## Cases

### [facebookresearch/spdl](../../analyses/facebookresearch__spdl.md)

- Evidence: [docs/source/optimization_techniques/direct_allocations.rst · torch.stack(parts, out=out) / unit.seal()](https://github.com/facebookresearch/spdl/blob/84fdf21ea03aa687436f824571b9555684502374/docs/source/optimization_techniques/direct_allocations.rst), [src/spdl/pipeline/_arena/_shm.py · shared-memory arena](https://github.com/facebookresearch/spdl/blob/84fdf21ea03aa687436f824571b9555684502374/src/spdl/pipeline/_arena/_shm.py)
- Use in training: Accumulate rollout batches directly in the final buffer (pinned/shared memory) to remove the post-stack copy
- Pitfalls: An exception before sealing cancels the reservation (never publish a half-written batch); no modification after sealing
- Pitfalls: One pool per worker (no shared write cursor)

```
with pool.reserve() as unit:
    ...
    torch.stack(parts, out=out)
    ticket = unit.seal()
```

