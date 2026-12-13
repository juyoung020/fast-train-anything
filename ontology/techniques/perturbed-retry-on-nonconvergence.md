# Retry unconverged points with Re lowered 1%, detect outliers (`perturbed-retry-on-nonconvergence`)

- Category: `convergence-control`
- Bottleneck: `correctness-risk`, `iteration-count`
- Repositories: 1

Also known as: Retry non-converged points with Re lowered by 1%, detect outliers

## Cases

### [jxjo/Xoptfoil2](../../analyses/jxjo__Xoptfoil2.md)

- Evidence: [src/fortran/xfoil_driver.f90 · try_fix_unconverged](https://github.com/jxjo/Xoptfoil2/blob/5a10807f06662d1519bbfa1f995cc3f7f03a0016/src/fortran/xfoil_driver.f90)
- Use in training: When the sim diverges, retry with a tiny input perturbation, verify the result with an outlier check, and record statistics.
- Pitfalls: Counted as failure if the fixed value is an outlier (is_outlier) or cl changes

