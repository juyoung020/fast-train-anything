# Blend outer iteration (target output → mass flow) updates with a relaxation factor (`under-relaxed-outer-iteration`)

- Category: `convergence-control`
- Bottleneck: `iteration-count`, `numerical-drift`
- Repositories: 1

Also known as: Update the outer iteration (target output -> mass flow) mixed with a relaxation factor

## Cases

### [nasa/turbo-design](../../analyses/nasa__turbo-design.md)

- Evidence: [turbodesign/turbine_spool.py · TurbineSpool.solve_massflow_for_power](https://github.com/nasa/turbo-design/blob/4be23d16d82d7d7264821f038937ba233cac7204/turbodesign/turbine_spool.py)
- Use in training: Prevent divergence with relaxation + clipping in environment-reset and calibration loops that contain a fixed-point iteration.
- Pitfalls: Defaults max_iter=8, relax=0.7, tol_rel=1e-3 - the caller must check whether the last value may be used without warning if it does not converge (inferred)

```
for _ in range(max_iter):
    ...
    if err_rel <= tol_rel: break
    mdot = float(np.clip(relax * mdot_update + (1.0 - relax) * achieved_mdot, lower, upper))
```

