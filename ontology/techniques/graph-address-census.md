# Inspect data_ptr and shape of every tensor baked into a CUDA Graph before and after reset, asserting against rebinding (p.data=...) (`graph-address-census`)

- Category: `verification`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Inspect data_ptr and shape of every tensor baked into CUDA Graphs before and after reset and assert against rebinding (p.data=...)

## Cases

### [KellerJordan/modded-nanogpt](../../analyses/KellerJordan__modded-nanogpt.md)

- Evidence: [track_1_short/perf/cuda_graphs/baked_addresses.py · baked_addresses / assert_addresses_unchanged](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/perf/cuda_graphs/baked_addresses.py)
- Use in training: Force training/env-reset code using graph capture to write only in place via address inspection.
- Pitfalls: rebinding makes the graph silently read and write freed memory.

```
census = {role: (t.data_ptr(), tuple(t.shape)) for role, t in roles}
...
moved = {role: (before[role], after.get(role)) for role in before if after.get(role) != before[role]}
assert not moved, f"rebound or reshaped across the reset (a graph baked them): {moved}"
```

