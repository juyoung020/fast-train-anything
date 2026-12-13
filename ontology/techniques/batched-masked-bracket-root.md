# Batch per-station scalar root finding as arrays, bracketing sign changes on a 64-point grid (`batched-masked-bracket-root`)

- Category: `vectorization`
- Bottleneck: `iteration-count`, `python-overhead`
- Repositories: 1

Also known as: Bundle per-station scalar root finding into arrays - bracket by sign change on a 64-point grid (choosing the root closest to the non-induced flow) and update only unconverged elements simultaneously with Illinois regula falsi via an active mask

## Cases

### [Setuav/PyThrust](../../analyses/Setuav__PyThrust.md)

- Evidence: [pythrust/propeller/bem.py · solve_stations (grid / change / active-mask Illinois loop)](https://github.com/Setuav/PyThrust/blob/2cf072e0457d9824e4ba0797fa828ce1e2243ae0/pythrust/propeller/bem.py)
- Use in training: Instead of running scalar Newton/Brent per environment, solving the whole batch as fixed-shape ops with a bracket grid + masked regula falsi enables GPU/vectorization (no branches).
- Pitfalls: Stations without a bracket are marked converged=False and NaN (instead of an exception)
- Pitfalls: The 64-point grid evaluation is a fixed upfront cost

```
grid = psi_low[:, None] + span[:, None] * (1.0 - 2.0 * _EDGE) * np.linspace(0.0, 1.0, _GRID_POINTS)[None, :]
...
for _ in range(_MAX_ITERATIONS):
    active = converged & (np.abs(b - a) > _PSI_TOLERANCE) & (fb != 0.0)
    if not active.any():
        break
    c = np.where(active, (a * fb - b * fa) / (fb - fa), b)
```

