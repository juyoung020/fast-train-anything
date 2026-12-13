# Memoize per-case state of the run matrix (iteration count, done flag) in CaseCache to avoid reparsing files across thousands of cases (`case-property-cache`)

- Category: `postprocessing-reduction`
- Bottleneck: `postprocessing-cost`
- Repositories: 1

Also known as: Memoize per-case state of the run matrix (iteration count, completion, etc.) in CaseCache to avoid re-parsing files when querying thousands of case states

## Cases

### [nasa/cape](../../analyses/nasa__cape.md)

- Evidence: [cape/cfdx/cntl.py · CaseCache (get_value / save_value / clear_case)](https://github.com/nasa/cape/blob/cb833c9bdb2439c5e951454e5f7c10c979597521/cape/cfdx/cntl.py)
- Use in training: A status board for large experiments (hyperparameter sweeps) caches per-run state and invalidates only on change
- Pitfalls: Must be invalidated with clear_case when a case is rerun

