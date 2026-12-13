# Separate physics integration and estimation-filter update rates with accumulators (`multirate-sensor-update`)

- Category: `kernel-structure`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Separate physics integration rate and estimation filter update rate with an accumulator

## Cases

### [emircansurucu/missile-guidance-sim](../../analyses/emircansurucu__missile-guidance-sim.md)

- Evidence: [sim_engine.m · sim_engine](https://github.com/emircansurucu/missile-guidance-sim/blob/ed26e8b8c29d588211186762e0877dbffdb5ee61/sim_engine.m)
- Use in training: Run low-rate observation/filter/control updates only at fixed intervals inside high-rate physics substeps to lower per-step cost.
- Pitfalls: Resetting the accumulator to 0 discards the remainder by which sample_counter exceeded filter_Ts, accumulating phase error (subtracting the residual is correct)

```
sample_counter = sample_counter + dt;
if sample_counter >= filter_Ts - 1e-8
    ...
    sample_counter = 0;
end
```

