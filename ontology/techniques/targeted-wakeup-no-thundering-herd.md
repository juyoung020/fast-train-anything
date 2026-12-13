# Split workers into A/B condvar teams and wake only as many as jobs; semaphore waiters on a separate channel (no mass wakeup of idle workers) (`targeted-wakeup-no-thundering-herd`)

- Category: `thread-sync-reduction`
- Bottleneck: `lock-contention`, `thread-oversubscription`
- Repositories: 1

Also known as: Split workers into A/B team condvars to wake only as many as there are tasks, with semaphore-waiting workers on a separate channel (prevents waking all idle workers)

## Cases

### [halide/Halide](../../analyses/halide__Halide.md)

- Evidence: [src/runtime/thread_pool_common.h · work_queue_t (a_team_size, target_a_team_size, wake_a_team, wake_b_team, wake_from_semaphore)](https://github.com/halide/Halide/blob/5d95a5ab2fbb8187f44f2dc6d1a1a6b1a417d466/src/runtime/thread_pool_common.h)
- Use in training: In CPU rollouts with frequent small tasks, signal only the needed count instead of broadcast
- Pitfalls: Thread count capped by HL_NUM_THREADS (clamp_num_threads); combined with other libraries do not exceed core count

```
// Workers sleep on one of two condition variables, to make it
// easier to wake up the right number if a small number of tasks
// are enqueued.
// Keeping it separate lets a
// semaphore release wake exactly the workers waiting on a semaphore,
// without a thundering herd of genuinely-idle workers waking only to
```

