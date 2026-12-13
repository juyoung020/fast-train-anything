# Transfer-learning adapter training a multi-task GP on related past experiment data (with task-selection cross-validation) (`warm-start-hpo-from-previous-trials`)

- Category: `warm-start-continuation`
- Bottleneck: `sample-efficiency`, `wallclock-eval-cost`
- Repositories: 4

Also known as: Continue search from previous fit state via warm_start + inject initial expressions via guesses / Resume HPO by feeding previous trials into the CMA-ES sampler (warm start) / Train a prior GP on previous study data and have the current study learn residuals (transfer learning)

## Cases

### [DLR-RM/CAPOF](../../analyses/DLR-RM__CAPOF.md)

- Evidence: [bbo/run_bbo.py · _cmaes_optimize (CmaEsSampler(source_trials=prev_trials))](https://github.com/DLR-RM/CAPOF/blob/ed0df49f32c5d6494a8a5a886d652e7f86844be7/bbo/run_bbo.py)
- Use in training: When training-based HPO is interrupted, reuse previous evaluations to initialize the sampler instead of discarding them.
- Pitfalls: Checks task, method and bounds compatibility before resuming (validate_resume_compatibility)
- Pitfalls: source_trials is an experimental Optuna feature

### [astroautomata/PySR](../../analyses/astroautomata__PySR.md)

- Evidence: [pysr/sr.py · warm_start, guesses](https://github.com/astroautomata/PySR/blob/a306393b1888d72fefab6c44b8ba3246a7c8fa67/pysr/sr.py)
- Use in training: Seed with populations from previous runs or human-known solutions to skip the early search phase.
- Pitfalls: Plugin runtime state is reinitialized every fit

### [facebook/Ax](../../analyses/facebook__Ax.md)

- Evidence: [ax/adapter/transfer_learning/adapter.py · TransferLearningAdapter](https://github.com/facebook/Ax/blob/4180d5fd07beec92575f7d051a1dc043768d9fb8/ax/adapter/transfer_learning/adapter.py), [ax/adapter/transfer_learning/task_selection_cv.py · compute_task_selection_cv](https://github.com/facebook/Ax/blob/4180d5fd07beec92575f7d051a1dc043768d9fb8/ax/adapter/transfer_learning/task_selection_cv.py)
- Use in training: Use past HPO results on similar envs/models to cut initial trials in a new HPO.
- Pitfalls: Unrelated past tasks actually hurt — select tasks via cross-validation

### [google/vizier](../../analyses/google__vizier.md)

- Evidence: [vizier/_src/algorithms/designers/gp/transfer_learning.py · combine_predictions_with_aux](https://github.com/google/vizier/blob/e2831ef6b072508e2943fee447198cc7dc7b57a9/vizier/_src/algorithms/designers/gp/transfer_learning.py), [vizier/_src/algorithms/designers/gp_bandit.py · VizierGPBandit._train_prior_gp](https://github.com/google/vizier/blob/e2831ef6b072508e2943fee447198cc7dc7b57a9/vizier/_src/algorithms/designers/gp_bandit.py)
- Use in training: Use past HPO results from the same env family to cut initial trials of new HPO.

