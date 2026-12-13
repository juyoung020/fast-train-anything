# Correct hierarchical design vectors to valid values and impute inactive variables to remove duplicate evaluations (`hierarchical-x-correction-imputation`)

- Category: `problem-structure`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Correct hierarchical design vectors to valid values and impute inactive variables to remove duplicate evals

## Cases

### [jbussemaker/SBArchOpt](../../analyses/jbussemaker__SBArchOpt.md)

- Evidence: [sb_arch_opt/design_space.py · ArchDesignSpace.correct_x / impute_x / imputation_ratio](https://github.com/jbussemaker/SBArchOpt/blob/b78705044ad45653e5e77d2f0e1dda67581d6096/sb_arch_opt/design_space.py), [sb_arch_opt/correction.py · EagerCorrectorBase / ClosestEagerCorrector](https://github.com/jbussemaker/SBArchOpt/blob/b78705044ad45653e5e77d2f0e1dda67581d6096/sb_arch_opt/correction.py)
- Use in training: For conditional hyperparameters (e.g. beta only when optimizer=Adam), impute inactive values to fixed ones so the same config is not run twice.
- Pitfalls: Eager correction needs enumeration of all valid design vectors — use lazy correction on combinatorial explosion

