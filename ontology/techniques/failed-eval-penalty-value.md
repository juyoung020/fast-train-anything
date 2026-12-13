# Failed or diverged sims get a large objective (value_if_failed) so evolution culls them (`failed-eval-penalty-value`)

- Category: `convergence-control`
- Bottleneck: `correctness-risk`, `wallclock-eval-cost`
- Repositories: 4

Also known as: Give failed or diverged sims a large objective value (value_if_failed) so they are naturally culled in evolution / Score infeasible candidates with an infinite objective value instead of an exception / Substitute extreme barrier values for failed evals / Treat failed and non-physical results as objective value 0

## Cases

### [UCBCFD/AirDbM](../../analyses/UCBCFD__AirDbM.md)

- Evidence: [airfoil_wrapper.m · if CLD_max_val > 300 || CLD_max_val < 0 ... error_flag = 55](https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/airfoil_wrapper.m)
- Use in training: Block diverged sim samples with a constant penalty so optimization does not stall
- Pitfalls: Failure and a truly bad design get the same value - the cause remains only in the err.flg file

### [jbussemaker/SBArchOpt](../../analyses/jbussemaker__SBArchOpt.md)

- Evidence: [sb_arch_opt/algo/pymoo_interface/storage_restart.py · ArchOptEvaluator._apply_extreme_barrier](https://github.com/jbussemaker/SBArchOpt/blob/b78705044ad45653e5e77d2f0e1dda67581d6096/sb_arch_opt/algo/pymoo_interface/storage_restart.py)
- Use in training: Ensures evolutionary algorithms reliably discard training runs that ended in NaN.

### [nasa/GlennOPT](../../analyses/nasa__GlennOPT.md)

- Evidence: [glennopt/base/individual.py · Individual.IsFailed](https://github.com/nasa/GlennOPT/blob/16acf43af875dac03cf64c2947d173e952546f39/glennopt/base/individual.py), [README.md · Why this tool?](https://github.com/nasa/GlennOPT/blob/16acf43af875dac03cf64c2947d173e952546f39/README.md)
- Use in training: In RL hyperparameter search, do not stop on diverged or NaN runs with an exception - record them with a penalty score and continue the search.
- Pitfalls: A penalty that is too large can break normalization (the surrogate scaler) (inferred)

### [the-dual-space/pysurrogate](../../analyses/the-dual-space__pysurrogate.md)

- Evidence: [src/pysurrogate/dace/fit.py · DaceFitError](https://github.com/the-dual-space/pysurrogate/blob/1c8b257b2b01f0a9cd473aa3d649cbbf04b49784/src/pysurrogate/dace/fit.py)
- Use in training: In HPO, record diverged and NaN training attempts as a large loss so the search continues.
- Pitfalls: Hidden automatic nugget increase (auto-repair) is deliberately not done - regularization is stated explicitly as noise

```
Raised instead of a bare ``Exception`` so theta optimizers can ``except`` it and
treat the offending theta as an infinite objective -- rejecting the step instead
of letting the failure abort the whole search. An infeasible theta should *score
badly*, not crash.
```

