# Preallocate log buffers before simulation and record at decimated intervals (`preallocated-decimated-logging`)

- Category: `data-pipeline`
- Bottleneck: `memory-bandwidth`, `memory-capacity`
- Repositories: 1

Also known as: Preallocate log buffers before simulation and record at reduced intervals

## Cases

### [emircansurucu/missile-guidance-sim](../../analyses/emircansurucu__missile-guidance-sim.md)

- Evidence: [sim_engine.m · sim_engine](https://github.com/emircansurucu/missile-guidance-sim/blob/ed26e8b8c29d588211186762e0877dbffdb5ee61/sim_engine.m)
- Use in training: For long-episode evaluation, preallocate interval-logging buffers instead of growing every step, and add a flag to disable logging entirely during training rollouts.
- Pitfalls: In dynamic dt-reduction phases, more steps hit the n_log cap early and later records are discarded
- Pitfalls: Monte Carlo calls needing only scalar summaries still pay full log buffer allocation/record/trim costs

```
max_steps = ceil(cfg.t_max / dt);
log_interval = round(cfg.log_dt / dt);
n_log = ceil(max_steps / log_interval) + 1;
data.T = zeros(1, n_log);
```

