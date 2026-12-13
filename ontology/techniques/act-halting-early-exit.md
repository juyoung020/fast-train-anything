# Halt iteration per position by ACT cumulative halting probability; exit the loop when all halt (`act-halting-early-exit`)

- Category: `divergence`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Stop recursion per position via ACT cumulative halting probability; exit the loop when all have halted

## Cases

### [kyegomez/OpenMythos](../../analyses/kyegomez__OpenMythos.md)

- Evidence: [open_mythos/main.py · ACTHalting / recurrent loop (halted, cumulative_p, still_running)](https://github.com/kyegomez/OpenMythos/blob/155430a88d2a98322fc4c79b2a067792c3c9579a/open_mythos/main.py)
- Use in training: In iterative-solver/adaptive-compute models, cut contributions with per-item masks and check global exit only every N iterations to reduce sync cost.
- Pitfalls: halted.all() triggers a GPU->CPU sync every iteration
- Pitfalls: Halted positions still run tensor ops (mask only) — real compute savings only when all have halted

```
still_running = ~halted
# Gate by still_running so halted positions contribute exactly once
if halted.all() and kv_cache is None:
    break
```

