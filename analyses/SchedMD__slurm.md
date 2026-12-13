# SchedMD/slurm

## Overview
HPC job scheduler (C). Unrelated to training loops, but it directly affects the wait time of cluster training and sweeps. Only `src/plugins/sched/backfill/backfill.c` (5.3k lines) was read closely.

## Speed claims
None.

## Techniques
1. **Backfill**: `_add_reservation` and `node_space_map_t`: short jobs fill gaps while honoring the reserved start of a priority job. Use in training: an exact `--time` for trial training runs.
2. **Time-resolution quantization**: `BACKFILL_RESOLUTION 60` (up to 3600 s).
3. **Search budget**: `DEF_BF_MAX_JOB_TEST 500`, `bf_max_time`, `bf_continue`.
4. **Lock yielding**: `_yield_locks`, yields for 0.5 s every 2 s, then rechecks for job changes.
5. The node set is a bitmap (`bitstr_t`) with intersection operations.

## Verification and measurement
- Could not be confirmed within this file's scope (estimated: testsuite).

## Anti-patterns
- Not applicable.

## Sources
- https://github.com/SchedMD/slurm/blob/bcacf8794e2ac4e7d6219ba15550d08f8c017e26/src/plugins/sched/backfill/backfill.c
