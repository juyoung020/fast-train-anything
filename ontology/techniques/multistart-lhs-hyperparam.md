# Batch-optimize GP ARD hyperparameters from multiple random starts and ensemble the top few (`multistart-lhs-hyperparam`)

- Category: `warm-start-continuation`
- Bottleneck: `ill-conditioning`, `iteration-count`, `sample-efficiency`
- Repositories: 2

Also known as: Batch-optimize GP ARD hyperparameters from many random starts and ensemble the top few / Hyperparameter optimization with LHS multi-start (n_start), returning to the best record on failure

## Cases

### [SMTorg/smt](../../analyses/SMTorg__smt.md)

- Evidence: [smt/surrogate_models/krg_based/krg_based.py · KrgBased._optimize_hyperparam (use_multistart, n_start)](https://github.com/SMTorg/smt/blob/2352b4b040a3e72bebd9dd0f10a518943e57b21c/smt/surrogate_models/krg_based/krg_based.py), [smt/surrogate_models/krg_based/likelihood_eval.py · _update_best_iteration (Cobyla failure recovery)](https://github.com/SMTorg/smt/blob/2352b4b040a3e72bebd9dd0f10a518943e57b21c/smt/surrogate_models/krg_based/likelihood_eval.py)
- Use in training: Use cheap multi-starts to avoid local solutions of a non-convex likelihood, and keep the best record even if optimization fails.
- Pitfalls: TNC does not support noise handling -> automatically switches to Cobyla

### [google/vizier](../../analyses/google__vizier.md)

- Evidence: [vizier/_src/algorithms/designers/gp_bandit.py · VizierGPBandit (_ard_random_restarts, _ensemble_size)](https://github.com/google/vizier/blob/e2831ef6b072508e2943fee447198cc7dc7b57a9/vizier/_src/algorithms/designers/gp_bandit.py)
- Use in training: Keep the GP out of bad local optima with few trials.
- Pitfalls: MaxValueEntropySearch cannot be used with ensembles (code check)

