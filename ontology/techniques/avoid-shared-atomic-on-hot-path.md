# Update the worker idle mask (shared cache line) atomically only on idle/active transitions, never while working (drops 2N atomic RMW per pump) (`avoid-shared-atomic-on-hot-path`)

- Category: `thread-sync-reduction`
- Bottleneck: `cache-miss`, `lock-contention`
- Repositories: 1

Also known as: Worker idle mask (shared cache line) atomically updated only on idle↔active transitions, untouched while working (removes 2N atomic RMWs per pump)

## Cases

### [iree-org/iree](../../analyses/iree-org__iree.md)

- Evidence: [runtime/src/iree/task/worker.c · iree_task_worker_pump_until_exit / iree_task_worker_mark_active](https://github.com/iree-org/iree/blob/d7527a5cff72bee3e268349bf6a2d6a28a01e428/runtime/src/iree/task/worker.c)
- Use in training: Keep CPU rollout workers from atomically updating shared counters/flags every step; write only on state changes
- Pitfalls: Hint-only values use relaxed ordering — must not be used for correctness-critical values

```
// Workers only touch the shared mask on actual state
// transitions (idle→active when waking, active→idle when sleeping). While
// spinning with work, the mask is untouched — avoiding 2N atomic RMWs per
// pump cycle on the shared cache line when N workers are all active.
// The idle mask is accessed with 'relaxed' order because it's just a hint.
```

