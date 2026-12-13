# Compute finite-difference dynamics derivatives only at skip-interval points (parallel), linear interpolation in between (`derivative-skip-interpolation`)

- Category: `differentiation`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Compute finite-difference dynamics derivatives only at skip-interval timesteps (in parallel) and linearly interpolate between

## Cases

### [google-deepmind/mujoco_mpc](../../analyses/google-deepmind__mujoco_mpc.md)

- Evidence: [mjpc/planners/model_derivatives.cc · ModelDerivatives::Compute(..., int skip)](https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/mjpc/planners/model_derivatives.cc)
- Use in training: In iLQR/gradient-based trajectory optimization compute expensive Jacobians at a subset of timesteps and interpolate.
- Pitfalls: interpolated derivative error in fast contact-change segments (inferred)

```
// evaluate derivatives
mjd_transitionFD(m, d, tol, mode, ...)
// interpolate derivatives
for (int t : interpolate_) { pool.Schedule(... interpolate A, B, C, D ...) }
```

