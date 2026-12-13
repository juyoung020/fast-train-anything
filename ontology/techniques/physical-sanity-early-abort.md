# Flag unphysical solutions when max velocity exceeds 10x freestream (only after the startup transient) (`physical-sanity-early-abort`)

- Category: `convergence-control`
- Bottleneck: `correctness-risk`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Judge a non-physical solution when max velocity exceeds 10x freestream (only after the startup transient)

## Cases

### [OwenTWebb/slipstream](../../analyses/OwenTWebb__slipstream.md)

- Evidence: [backend/app/runner.py · Runner._speed_not_physical (MAX_SPEED_FACTOR = 10.0, MAX_SPEED_MIN_ITER = 100)](https://github.com/OwenTWebb/slipstream/blob/11a127cfa138ca7a73b39753df79719809ca4c9b/backend/app/runner.py)
- Use in training: Monitor physical limit (velocity, energy) violations in sim rollouts to cut diverging episodes early and keep them out of the results
- Pitfalls: Even when residuals look healthy, an internal cavity jet in a broken STL (measured at 900x freestream) contaminates the force integral - missed if you look only at residuals
- Pitfalls: With a prop disk the startup transient is long (up to about iteration 80), so the start of judgment must be delayed

```
start = max(cls.MAX_SPEED_MIN_ITER, cls.AUTOSTOP_MIN_FRAC * iterations)
return (umax is not None and it >= start and umax > cls.MAX_SPEED_FACTOR * u0)
```

