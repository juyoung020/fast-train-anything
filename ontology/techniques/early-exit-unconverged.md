# During optimization, abort remaining analyses if any operating point fails to converge (`early-exit-unconverged`)

- Category: `divergence`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

## Cases

### [jxjo/Xoptfoil2](../../analyses/jxjo__Xoptfoil2.md)

- Evidence: [src/fortran/eval.f90 · local_xfoil_options%exit_if_unconverged = .true.](https://github.com/jxjo/Xoptfoil2/blob/5a10807f06662d1519bbfa1f995cc3f7f03a0016/src/fortran/eval.f90)
- Use in training: Once a candidate evaluation is known to fail, skip the remaining evaluations to save budget.

