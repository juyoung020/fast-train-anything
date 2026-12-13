# One generic reference implementation + fast path enabled only for exact types, dtypes and size ranges, auto-fallback outside, public API unchanged (`domain-gated-fast-path`)

- Category: `verification`
- Bottleneck: `correctness-risk`, `developer-time`
- Repositories: 1

Also known as: One general reference implementation + a fast path enabled only in exact type, dtype and size regions, with automatic fallback outside the region and an unchanged public API

## Cases

### [optiland/optiland](../../analyses/optiland__optiland.md)

- Evidence: [docs/developers_guide/performance_internals.rst · The equivalence rule / Overview table](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/docs/developers_guide/performance_internals.rst), [optiland/surfaces/_trace_plan.py · trace_with_plan (returns False outside the region)](https://github.com/optiland/optiland/blob/0143aa7a5bbf36581db7af23af17006c96a4e812/optiland/surfaces/_trace_plan.py)
- Use in training: Enable the environment step's CUDA/compiled path only in supported configurations and use the original path otherwise - guarantee results by bit comparison
- Pitfalls: Subclasses can change steps, so check with type(x) is T rather than isinstance
- Pitfalls: Document a disable switch (_ENABLED) and a verification spy point for every fast path

```
In a stated domain, a fast path gives results that are bit-identical to the
results of the generic code. Outside that domain, the generic code runs.
The type checks are exact (type(x) is T), because a subclass can add a step.
```

