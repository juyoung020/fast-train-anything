# Sharding propagation in nested loop levels (user priority iterations, then op priority with elementwise/reshape first) (`sharding-propagation-priority`)

- Category: `parallelism-model`
- Bottleneck: `communication`, `developer-time`, `memory-capacity`
- Repositories: 1

Also known as: Run sharding propagation as a nested loop hierarchy (user-priority iteration -> op priority (elementwise and reshape first, dot and reduce later) -> aggressive propagation for conflict resolution -> conflict-free basic propagation)

## Cases

### [openxla/shardy](../../analyses/openxla__shardy.md)

- Evidence: [docs/propagation.md · Conflict resolution hierarchy](https://github.com/openxla/shardy/blob/0d92e32d7e3eb2101665383d2f8ece50e4107050/docs/propagation.md), [shardy/dialect/sdy/transforms/propagation/aggressive_propagation.cc · AggressivePropagationPass](https://github.com/openxla/shardy/blob/0d92e32d7e3eb2101665383d2f8ece50e4107050/shardy/dialect/sdy/transforms/propagation/aggressive_propagation.cc)
- Use in training: Give priorities in the order batch parallel -> tensor parallel -> ZeRO and increase sharding gradually while checking communication and memory changes
- Pitfalls: Aggressive propagation reduces memory but can increase communication

```
at iteration `i` we propagate all dimension shardings that have priority `<=i`
The "pass-through" operations (e.g., element-wise operations and reshape) have the highest priority,
while operations with shape transformation (e.g., dot and reduce) have lower priority.
Higher aggressiveness can reduce the memory footprint at the cost of potential communication.
```

