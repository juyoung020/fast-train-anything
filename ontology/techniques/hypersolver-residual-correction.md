# Small network learns and corrects the local error of a large-step integrator normalized by h^(p+1) (hypersolver) (`hypersolver-residual-correction`)

- Category: `model-reduction`
- Bottleneck: `iteration-count`, `wallclock-eval-cost`
- Repositories: 1

Also known as: A small network learns and corrects the local error of a large-step numerical integrator, normalized by h^(p+1) (hypersolver)

## Cases

### [NeuroDiffGym/neurodiffeq](../../analyses/NeuroDiffGym__neurodiffeq.md)

- Evidence: [neurodiffeq/hypersolver/hypersolver.py · Hypersolver.__init__, Hypersolver.fit](https://github.com/NeuroDiffGym/neurodiffeq/blob/df47923878f39377bd45922a0654f79849488452/neurodiffeq/hypersolver/hypersolver.py)
- Use in training: Replace an RL sim with a large-dt low-order integration + learned correction to reduce RHS calls per step
- Pitfalls: No correction guarantee outside the trained step size h and trajectory distribution
- Pitfalls: DiscreteSolution1D interpolation is a double Python loop (slow evaluation)

```
R = us_no_head - us_no_tail - self.h * hstack(self.numerical_solver.step(self.func, split_columns(us_no_tail), self.ts[:-1], self.h))
self.residual = R / self.h ** (self.numerical_solver.order + 1)
```

