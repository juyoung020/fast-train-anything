# openxla/shardy — sharding propagation and partitioner

Commit `0d92e32d7e3eb2101665383d2f8ece50e4107050`. Read the documentation and part of the passes. relevance partial (multi-device only).

## Techniques
1. **Conflict resolution hierarchy** (`sharding-propagation-priority`): user-priority iteration → operation priority (elementwise and reshape first) → aggressive (less memory, more communication) → basic.
2. **Factor-based rules** (`factor-based-sharding-rule`): propagates along factors instead of dimensions, reshape uses compound factors.
3. **Explicit resharding → collective communication** (`explicit-reshard-to-collectives`).
4. **MPMD pipeline schedule** (`pipeline-schedule-control-deps`): happens-before comparator → control dependencies → topological sort.
5. **Stage recomputation** (`rematerialize-to-peak-memory`): `-mpmd-remat-fragment`.

## Sources
- https://github.com/openxla/shardy/blob/0d92e32d7e3eb2101665383d2f8ece50e4107050/docs/propagation.md
- https://github.com/openxla/shardy/blob/0d92e32d7e3eb2101665383d2f8ece50e4107050/docs/mpmd/mpmd_optimize_passes.md
- https://github.com/openxla/shardy/blob/0d92e32d7e3eb2101665383d2f8ece50e4107050/shardy/dialect/sdy/transforms/export/reshard_to_collectives.cc
