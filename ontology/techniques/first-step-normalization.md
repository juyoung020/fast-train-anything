# First step without curvature info uses 1//d/, later steps start at alpha=1 (`first-step-normalization`)

- Category: `warm-start-continuation`
- Bottleneck: `iteration-count`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Start with 1/|d| for the first step with no curvature information and alpha=1 afterward

## Cases

### [PatWie/CppNumericalSolvers](../../analyses/PatWie__CppNumericalSolvers.md)

- Evidence: [include/cppoptlib/solver/lbfgs.h · Initial line-search step](https://github.com/PatWie/CppNumericalSolvers/blob/a675d14e43492a409bdd4df9621915f86afcbccd/include/cppoptlib/solver/lbfgs.h)
- Use in training: Normalize the first step whose scale is unknown, then trust the model-provided scale and accept with a single evaluation.

```
// raw gradient direction has unknown scale so normalize the first trial
// step as `1 / ||d||`.  Once we have at least one correction pair ... `alpha_init = 1`
```

