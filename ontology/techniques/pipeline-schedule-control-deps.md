# Add must-run-before control deps between pipeline fragments and topologically sort to implement 1F1B etc., then remove the deps (`pipeline-schedule-control-deps`)

- Category: `parallelism-model`
- Bottleneck: `activation-memory`, `gpu-idle`
- Repositories: 1

Also known as: Insert control dependencies with a 'must run first' comparator on pipeline-parallel fragments and implement schedules such as 1F1B by topological sort, then remove the control dependencies

## Cases

### [openxla/shardy](../../analyses/openxla__shardy.md)

- Evidence: [docs/mpmd/mpmd_optimize_passes.md · -mpmd-pipeline-scheduler / -mpmd-rule-based-schedule](https://github.com/openxla/shardy/blob/0d92e32d7e3eb2101665383d2f8ece50e4107050/docs/mpmd/mpmd_optimize_passes.md)
- Use in training: Express the pipeline-parallel schedule as a compiler graph-ordering problem to reduce bubbles
- Pitfalls: Fails if the rules create a circular dependency

```
For each fragment `f1` that must be scheduled before `f2`, the scheduler
pass creates a control-dependency from `f1` to `f2`. Then, it applies a
topological sort on the module to guarantee that all dependencies are respected
```

