# Iterative solvers (Jacobi, multigrid V-cycle, smoother) as fixed-count lax.scan, skipped via cond once converged (`fixed-iteration-scan-solver`)

- Category: `divergence`
- Bottleneck: `branch-divergence`, `host-sync`
- Repositories: 1

## Cases

### [arriemeijer-creator/AeroJAX](../../analyses/arriemeijer-creator__AeroJAX.md)

- Evidence: [pressure_solvers/multigrid_solver.py · poisson_multigrid](https://github.com/arriemeijer-creator/AeroJAX/blob/9e4fa16d5faa7b711ed546be19afad5806562430/pressure_solvers/multigrid_solver.py), [pressure_solvers/multigrid_solver.py · poisson_jacobi](https://github.com/arriemeijer-creator/AeroJAX/blob/9e4fa16d5faa7b711ed546be19afad5806562430/pressure_solvers/multigrid_solver.py)
- Use in training: Fixed-count scan for inner iterative solves in envs enables jit and backprop without host sync.
- Pitfalls: Estimated: under vmap batching lax.cond becomes select, so V-cycles keep computing even after convergence
- Pitfalls: Default v_cycles=1 (step_pure); real-time over accuracy

```
def v_cycle_step(carry, i):
    p, converged = carry
    p_new = jax.lax.cond(converged, lambda: p, lambda: v_cycle(p, b, mask, 0))
    residual_norm_sq = jnp.sum(residual**2) * dx * dy   # avoid sqrt
    converged_new = residual_norm_sq < tolerance**2
p_final, _ = jax.lax.scan(v_cycle_step, (p, False), jnp.arange(v_cycles))[0]
```

