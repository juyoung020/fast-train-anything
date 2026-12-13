# On NaN/Inf return the last finite state to prevent endless iteration (`nonfinite-guard-early-return`)

- Category: `convergence-control`
- Bottleneck: `correctness-risk`, `iteration-count`
- Repositories: 1

Also known as: Return the last finite state on reaching NaN/Inf to prevent infinite iteration

## Cases

### [PatWie/CppNumericalSolvers](../../analyses/PatWie__CppNumericalSolvers.md)

- Evidence: [include/cppoptlib/solver/lbfgs.h · non-finite objective guard](https://github.com/PatWie/CppNumericalSolvers/blob/a675d14e43492a409bdd4df9621915f86afcbccd/include/cppoptlib/solver/lbfgs.h)
- Use in training: Put a guard in training/optimization loops that returns to the last good checkpoint when NaN is detected.

```
// Return the last finite state so the outer stopping criterion fires on the
// zero x-delta and the caller gets a usable result rather than
// grinding through thousands of NaN iterations.
```

