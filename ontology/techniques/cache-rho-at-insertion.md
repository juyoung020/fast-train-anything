# Compute rho=1/(s·y) once on pair insertion and store in the circular buffer (`cache-rho-at-insertion`)

- Category: `memory-layout`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Compute rho=1/s·y once at pair insertion and store it in the circular buffer

## Cases

### [PatWie/CppNumericalSolvers](../../analyses/PatWie__CppNumericalSolvers.md)

- Evidence: [include/cppoptlib/solver/lbfgs.h · rho_memory_ / two-loop recursion](https://github.com/PatWie/CppNumericalSolvers/blob/a675d14e43492a409bdd4df9621915f86afcbccd/include/cppoptlib/solver/lbfgs.h)
- Use in training: Store invariants that would be recomputed every iteration at creation time.

```
// `rho = 1 / s^T y` was computed once at pair insertion ... The
// previous per-iteration recomputation ... cost two extra dot products per pair per iteration.
```

