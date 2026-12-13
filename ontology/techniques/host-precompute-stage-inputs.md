# Pre-interpolate RK4 stage times and control inputs on the host and pass as arrays (removes data-dependent branches inside jit) (`host-precompute-stage-inputs`)

- Category: `divergence`
- Bottleneck: `branch-divergence`, `recompilation`
- Repositories: 1

Also known as: Pre-interpolate time and control inputs for each RK4 stage on the host and pass as arrays (removes data-dependent branches inside jit)

## Cases

### [alphabench/aeroid](../../analyses/alphabench__aeroid.md)

- Evidence: [src/aeroid/autodiff.py · _JaxRollout.__init__ (stage_times, stage_controls)](https://github.com/alphabench/aeroid/blob/3c876ee2068a672536b16abb009cce8c2c55052f/src/aeroid/autodiff.py)
- Use in training: Sims using recorded pilot inputs or wind time series should pre-expand per-substep inputs to remove search/interpolation branches inside kernels/jit.

```
# host-side precomputation: RK4 stage times and controls for every
# interval and substep -> no data-dependent control flow inside jit
stage_controls[k, i, stage] = interpolant(float(t_stage))
```

