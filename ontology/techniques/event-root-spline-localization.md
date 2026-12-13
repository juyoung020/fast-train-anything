# Find event-function zeros with brentq on a spline built from recent step points (`event-root-spline-localization`)

- Category: `divergence`
- Bottleneck: `correctness-risk`, `wallclock-eval-cost`
- Repositories: 1

## Cases

### [nasa/condor](../../analyses/nasa__condor.md)

- Evidence: [src/condor/solvers/sweeping_gradient_method.py · SolverSciPyBase.find_root](https://github.com/nasa/condor/blob/272b8d5c86e49f8fa5682433fca2d3ea6a3b3808/src/condor/solvers/sweeping_gradient_method.py)
- Use in training: In sims with events such as collision and touchdown, find event times on the interpolation without rewinding the integrator to cut cost.
- Pitfalls: Lowers the spline degree when there are few points right after an event (k<=3). Simultaneous events are stored separately with separate_events

```
k = min(num_points_since_last_event - 1, 3)
g_spl = make_interp_spline(spline_ts[time_sort], spline_gs[time_sort], k=k)
x_spl = make_interp_spline(spline_ts[time_sort], spline_xs[time_sort], k=k)
set_t = self.rootfinder(find_function, ...)
```

