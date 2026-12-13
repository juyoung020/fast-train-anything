# Loop as one fold node: fixed-size graph regardless of length (`scan-fold-constant-graph`)

- Category: `jit-compilation`
- Bottleneck: `memory-capacity`, `recompilation`
- Repositories: 1

Also known as: Loop as a single fold node - fixed-size graph independent of length

## Cases

### [PineTreeLabs/archimedes](../../analyses/PineTreeLabs__archimedes.md)

- Evidence: [src/archimedes/_core/_function/_control_flow.py · scan](https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/_core/_function/_control_flow.py)
- Use in training: Use scan for rollouts, Kalman filters and multi-step integration to keep the trace and derivative graph size independent of the horizon
- Pitfalls: Unrolling with a Python for makes graph size proportional to the horizon

```
# the compiled ``scan`` is more efficient for long loops because it creates a
# fixed-size computational graph regardless of loop length.
# scan_func = specialized_func.func.mapaccum(length, {"base": unroll})
scan_func = specialized_func.func.fold(length)
```

