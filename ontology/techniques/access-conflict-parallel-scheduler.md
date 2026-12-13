# Run non-conflicting systems in parallel automatically via bitsets of per-system component access conflicts (`access-conflict-parallel-scheduler`)

- Category: `cpu-parallel`
- Bottleneck: `developer-time`, `load-imbalance`
- Repositories: 1

Also known as: Auto-parallel execution of non-conflicting systems via per-system component access-set conflict bitsets

## Cases

### [bevyengine/bevy](../../analyses/bevyengine__bevy.md)

- Evidence: [crates/bevy_ecs/src/schedule/executor/multi_threaded.rs · MultiThreadedExecutor (conflicting_systems: FixedBitSet)](https://github.com/bevyengine/bevy/blob/3818d2003a0f3f1ac4b7ed188a60995cbccfcfcc/crates/bevy_ecs/src/schedule/executor/multi_threaded.rs)
- Use in training: Declaring sim stages (physics, sensors, reward) as read/write sets auto-parallelizes independent stages.
- Pitfalls: Exclusive systems and deferred commands (apply_deferred) become sync points

```
/// The set of systems whose `component_access_set()` conflicts with this one.
conflicting_systems: FixedBitSet,
/// Runs the schedule using a thread pool. Non-conflicting systems can run in parallel.
```

