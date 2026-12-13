# Release the global lock every 2 s during long searches to serve RPCs (`periodic-lock-yield`)

- Category: `thread-sync-reduction`
- Bottleneck: `lock-contention`, `tail-latency`
- Repositories: 1

Also known as: Release the global lock every 2 s during a long search to handle RPCs

## Cases

### [SchedMD/slurm](../../analyses/SchedMD__slurm.md)

- Evidence: [src/plugins/sched/backfill/backfill.c · _yield_locks, YIELD_INTERVAL 2000000, YIELD_SLEEP 500000](https://github.com/SchedMD/slurm/blob/bcacf8794e2ac4e7d6219ba15550d08f8c017e26/src/plugins/sched/backfill/backfill.c)
- Use in training: For work that locks the shared state of async collectors and learners for a long time, release the lock periodically so other threads do not starve.
- Pitfalls: Job state may change between yields, so job_updated must be rechecked

