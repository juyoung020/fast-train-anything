# Pickle evaluation results every batch → restart from previous results (`checkpoint-restart-optimizer`)

- Category: `data-pipeline`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Pickle evaluation results each batch → restart from previous results

## Cases

### [jbussemaker/SBArchOpt](../../analyses/jbussemaker__SBArchOpt.md)

- Evidence: [sb_arch_opt/algo/pymoo_interface/storage_restart.py · ArchOptEvaluator(n_batch) / _store_intermediate / initialize_from_previous_results](https://github.com/jbussemaker/SBArchOpt/blob/b78705044ad45653e5e77d2f0e1dda67581d6096/sb_arch_opt/algo/pymoo_interface/storage_restart.py)
- Use in training: Long HPO campaigns save the cumulative population each batch to resume after interruption without wasted evals.
- Pitfalls: pickle may break when the code version changes

