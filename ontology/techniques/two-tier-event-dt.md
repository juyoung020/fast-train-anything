# Switch to a fine timestep (dt_fine) only near critical events (`two-tier-event-dt`)

- Category: `convergence-control`
- Bottleneck: `numerical-drift`, `wallclock-eval-cost`
- Repositories: 1

## Cases

### [emircansurucu/missile-guidance-sim](../../analyses/emircansurucu__missile-guidance-sim.md)

- Evidence: [sim_engine.m · sim_engine](https://github.com/emircansurucu/missile-guidance-sim/blob/ed26e8b8c29d588211186762e0877dbffdb5ee61/sim_engine.m)
- Use in training: For CPU single-trajectory evaluation or precision checks near contact/terminal phases, reduce compute by not integrating the whole horizon at fine steps.
- Pitfalls: Calls the relative-geometry function redundantly every step to check range, and on entering fine steps the log array size is computed from the coarse dt, so later logs can be dropped
- Pitfalls: In GPU batch sims, per-entity dt branching causes warp divergence, so fixed substeps or masking are better

```
if geo_check.R < 1000
    dt = cfg.dt_fine;
else
    dt = cfg.dt;
end
```

