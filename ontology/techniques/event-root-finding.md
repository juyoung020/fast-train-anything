# Detect event function sign changes, then locate the exact discontinuity time with brentq (`event-root-finding`)

- Category: `convergence-control`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Detect an event-function sign change and find the exact discontinuity time with brentq

## Cases

### [simupy/simupy](../../analyses/simupy__simupy.md)

- Evidence: [simupy/block_diagram.py · DEFAULT_EVENT_FINDER = brentq / collect_integrator_results](https://github.com/simupy/simupy/blob/1c2c43af5d2363b8e85628a0681d2598ee00dd00/simupy/block_diagram.py)
- Use in training: Use only in verification sims needing accuracy (collision times); for large training sims, fixed steps + masks are better
- Pitfalls: xtol 2e-12 by default - in systems with frequent events (contact) the root-finding cost dominates (inferred)

```
if np.any(np.sign(prev_events) != np.sign(events)) & (...):
```

