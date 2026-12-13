# Accept L-BFGS pairs by the relative criterion s·y > eps·/s/·/y/ (drop absolute and overly aggressive cautious criteria) (`relative-curvature-guard`)

- Category: `gradient-based`
- Bottleneck: `iteration-count`, `numerical-drift`
- Repositories: 1

Also known as: Accept L-BFGS pairs by the relative criterion s·y > eps·|s|·|y| (dropping absolute and aggressive cautious criteria)

## Cases

### [PatWie/CppNumericalSolvers](../../analyses/PatWie__CppNumericalSolvers.md)

- Evidence: [include/cppoptlib/solver/lbfgs.h · Lbfgs::OptimizationStep (Curvature Condition Check)](https://github.com/PatWie/CppNumericalSolvers/blob/a675d14e43492a409bdd4df9621915f86afcbccd/include/cppoptlib/solver/lbfgs.h)
- Effect: claim: Fixes the problem of 76% of valid pairs rejected on MGH 10 Meyer; source: include/cppoptlib/solver/lbfgs.h; conditions: code comment
- Use in training: When fitting policy/system-identification parameters with L-BFGS, make the curvature check a scale-invariant relative criterion.
- Pitfalls: The absolute criterion |s^T y|<eps silently discards valid pairs at small scales near convergence

```
// accept the pair iff `s^T y > eps_machine * ||s|| * ||y||`. ...
// The earlier cautious update `s^T y > ||s||^2 * ||g|| * 1e-6` was too aggressive on badly-scaled
// problems with large `||g||` (e.g. MGH 10 Meyer rejected 76% of
// otherwise-valid pairs, crippling the history buffer).
```

