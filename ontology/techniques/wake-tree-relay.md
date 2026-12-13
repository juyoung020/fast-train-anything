# Woken workers take part of desired_wake and wake other idle workers in a chain (no serial latency of one thread waking N) (`wake-tree-relay`)

- Category: `thread-sync-reduction`
- Bottleneck: `latency-bound`, `thread-oversubscription`
- Repositories: 1

Also known as: A woken worker takes part of the desired wake count (desired_wake) and chain-wakes other idle workers (removes the serial latency of one thread waking N)

## Cases

### [iree-org/iree](../../analyses/iree-org__iree.md)

- Evidence: [runtime/src/iree/task/worker.c · iree_task_worker_relay_wake](https://github.com/iree-org/iree/blob/d7527a5cff72bee3e268349bf6a2d6a28a01e428/runtime/src/iree/task/worker.c)
- Use in training: Spread wakeups in a tree for synchronous rollouts that must wake many CPU workers at once
- Pitfalls: A wait token (prepare_wait) must prevent the check-then-sleep race to avoid lost work

```
// Propagate the wake tree: claim a share of desired_wake and wake
// additional idle workers before we start draining. This runs every
// iteration (not just on wake) since new work may arrive while draining.
```

