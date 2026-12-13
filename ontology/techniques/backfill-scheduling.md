# Backfill short jobs into gaps without delaying reserved starts of higher-priority jobs (`backfill-scheduling`)

- Category: `scheduling-batching`
- Bottleneck: `load-imbalance`, `straggler`
- Repositories: 1

Also known as: Fill gaps with short jobs without delaying the reserved start of high-priority jobs

## Cases

### [SchedMD/slurm](../../analyses/SchedMD__slurm.md)

- Evidence: [src/plugins/sched/backfill/backfill.c · _add_reservation, node_space_map_t, _try_sched](https://github.com/SchedMD/slurm/blob/bcacf8794e2ac4e7d6219ba15550d08f8c017e26/src/plugins/sched/backfill/backfill.c)
- Use in training: When running HPO and seed sweeps on a GPU cluster, giving accurate --time to short trial runs fills idle nodes between large training jobs and cuts wait time.
- Pitfalls: The more accurate the job time limit, the better the backfill works - over-stating prevents fitting into gaps (inferred)

