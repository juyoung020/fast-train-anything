# Dormand–Prince embedded error + FSAL + dense output (`embedded-rk-fsal-dense`)

- Category: `convergence-control`
- Bottleneck: `iteration-count`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Dormand-Prince embedded error + FSAL + dense output

## Cases

### [YudoTLE/openballistics](../../analyses/YudoTLE__openballistics.md)

- Evidence: [core/include/openballistics/integrators/rk45.hpp · rk45::do_step / next_dt / integrate_basic / integrate_dense](https://github.com/YudoTLE/openballistics/blob/c317f62a964316e65a9bb1302e6a823d564c3cd5/core/include/openballistics/integrators/rk45.hpp)
- Use in training: When finding event times and closest points, reduce RHS evaluations with embedded error control + dense output instead of a fixed small dt.
- Pitfalls: Per-entity variable dt does not fit GPU batching - for single trajectories on CPU

```
if (err <= 1.0) { t += dt; std::swap(x, xnew); std::swap(k1, k7); k1_valid = true; }  // FSAL
dt = next_dt(dt, err, dtmax);   // clamp(0.9*err^-0.2, 0.1, 5.0)
```

