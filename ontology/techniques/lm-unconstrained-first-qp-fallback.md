# LM step tries unconstrained Cholesky first, warm-started QP only on bound violations (`lm-unconstrained-first-qp-fallback`)

- Category: `gradient-based`
- Bottleneck: `iteration-count`, `wallclock-eval-cost`
- Repositories: 1

Also known as: LM step does unconstrained Cholesky first and a warm-started QP only on bound violation

## Cases

### [PineTreeLabs/archimedes](../../analyses/PineTreeLabs__archimedes.md)

- Evidence: [src/archimedes/optimize/_lm.py · _compute_step](https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/optimize/_lm.py)
- Use in training: LM implementation pattern for bounded sim-parameter estimation (sim-to-real calibration)
- Pitfalls: Fall back to a simple clip if the QP fails

```
L = np.linalg.cholesky(H_damped)
...
if not violates_bounds: return step
qp_solver.update(P=H_damped, q=grad, l=l_qp, u=u_qp)
qp_solver.warm_start(x=np.clip(step, l_qp, u_qp))
```

