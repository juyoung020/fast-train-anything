# Cap jobs tested and time per cycle (bf_max_job_test=500, bf_max_time) (`bounded-search-budget`)

- Category: `convergence-control`
- Bottleneck: `algorithmic-complexity`, `tail-latency`
- Repositories: 1

Also known as: Per-cycle caps on the number of jobs checked and time (bf_max_job_test=500, bf_max_time)

## Cases

### [SchedMD/slurm](../../analyses/SchedMD__slurm.md)

- Evidence: [src/plugins/sched/backfill/backfill.c · DEF_BF_MAX_JOB_TEST 500, bf_max_time, bf_continue](https://github.com/SchedMD/slurm/blob/bcacf8794e2ac4e7d6219ba15550d08f8c017e26/src/plugins/sched/backfill/backfill.c)
- Use in training: Fix a per-cycle budget for auxiliary search (planning, lookup) inside the training loop to prevent tail latency.

