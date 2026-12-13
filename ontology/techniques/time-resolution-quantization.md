# Quantize future resource maps to 60 s resolution (`time-resolution-quantization`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Quantize the future resource map to 60 s resolution

## Cases

### [SchedMD/slurm](../../analyses/SchedMD__slurm.md)

- Evidence: [src/plugins/sched/backfill/backfill.c · BACKFILL_RESOLUTION 60 (max 3600), bf_resolution](https://github.com/SchedMD/slurm/blob/bcacf8794e2ac4e7d6219ba15550d08f8c017e26/src/plugins/sched/backfill/backfill.c)
- Use in training: Inferred: in event-based sims and schedule search, quantize the time axis coarsely to reduce the state count.
- Pitfalls: Coarser resolution is faster but misses gaps

