# Group the graph into device execution partitions and schedule streams so independent partitions run concurrently (synchronized only by timeline fences) (`async-stream-partitioning`)

- Category: `launch-sync`
- Bottleneck: `gpu-idle`, `host-sync`, `launch-overhead`
- Repositories: 1

Also known as: Stream-schedule the graph into device execution partitions so independent partitions run concurrently (synced only by timeline fences)

## Cases

### [iree-org/iree](../../analyses/iree-org__iree.md)

- Evidence: [compiler/src/iree/compiler/Dialect/Stream/Transforms/ScheduleExecution.cpp · ScheduleExecutionPass](https://github.com/iree-org/iree/blob/d7527a5cff72bee3e268349bf6a2d6a28a01e428/compiler/src/iree/compiler/Dialect/Stream/Transforms/ScheduleExecution.cpp), [compiler/src/iree/compiler/Dialect/Stream/Transforms/ScheduleConcurrency.cpp · ScheduleConcurrencyPass](https://github.com/iree-org/iree/blob/d7527a5cff72bee3e268349bf6a2d6a28a01e428/compiler/src/iree/compiler/Dialect/Stream/Transforms/ScheduleConcurrency.cpp)
- Use in training: Put independent training-step stages (env step, replay sampling, logging reductions) on separate streams/queues tied only by events to remove GPU idle

```
// Incremental builder for a partitioned region of executable work.
// Must be constructed in a topological order of all partitions.
```

