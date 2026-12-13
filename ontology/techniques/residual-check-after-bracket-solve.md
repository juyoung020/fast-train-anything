# Recheck convergence by physical residual (mass-flow relative error), not root-finder xtol (`residual-check-after-bracket-solve`)

- Category: `convergence-control`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Re-check convergence with a physical residual (mass-flow relative error) rather than the root-finding xtol

## Cases

### [nasa/turbo-design](../../analyses/nasa__turbo-design.md)

- Evidence: [turbodesign/centrifugal/solver.py · _solve_coupled_meridional_velocity](https://github.com/nasa/turbo-design/blob/4be23d16d82d7d7264821f038937ba233cac7204/turbodesign/centrifugal/solver.py)
- Use in training: When using implicit solves inside a sim (trim, contact, equilibrium), check convergence by physical residual instead of iteration count and xtol and surface failures as exceptions to prevent silently wrong data.
- Pitfalls: Even with a small bracket width the residual can be large if the function is steep - recompute the residual before trusting the return value

```
# brentq's xtol bounds the bracket on Cm, not the physical mass-flux
# residual at the returned root, checking it is below residual_tol (relative to mdot)
Cm, info = brentq(residual, eps, V_star, xtol=1e-10, maxiter=max_iter, full_output=True)
if rel_resid > residual_tol: raise NotConverged(...)
```

