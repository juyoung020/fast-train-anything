# Sobol initial-trial rule (2x parameter count, at most 1/5 of budget, at least 5) then switch to GP BO (`space-filling-initial-design`)

- Category: `hyperparameter-optimization`
- Bottleneck: `sample-efficiency`, `wallclock-eval-cost`
- Repositories: 3

Also known as: First trial at the search space center, then quasi-random up to num_seed_trials / Maximin LHS for surrogate and search initial points, with incremental design that avoids existing points / Sobol initial-trial rule (2× parameter count, at most 1/5 of total budget, minimum 5), then switch to GP BO

## Cases

### [facebook/Ax](../../analyses/facebook__Ax.md)

- Evidence: [ax/generation_strategy/dispatch_utils.py · calculate_num_initialization_trials](https://github.com/facebook/Ax/blob/4180d5fd07beec92575f7d051a1dc043768d9fb8/ax/generation_strategy/dispatch_utils.py), [ax/generation_strategy/dispatch_utils.py · choose_generation_strategy_legacy](https://github.com/facebook/Ax/blob/4180d5fd07beec92575f7d051a1dc043768d9fb8/ax/generation_strategy/dispatch_utils.py)
- Use in training: Set the explore/exploit ratio by rule once the training-trial budget N is fixed.
- Pitfalls: Batch trials get one init round. Already completed initial trials can be subtracted
- Pitfalls: SAASBO (sparse axis-aligned prior) option for high dimensions

```
ret = 2 * num_tunable_parameters
if num_trials is not None: ret = min(ret, num_trials // 5)
return max(ret, 5)
```

### [google/vizier](../../analyses/google__vizier.md)

- Evidence: [vizier/_src/algorithms/designers/gp_bandit.py · VizierGPBandit (_num_seed_trials)](https://github.com/google/vizier/blob/e2831ef6b072508e2943fee447198cc7dc7b57a9/vizier/_src/algorithms/designers/gp_bandit.py)
- Use in training: Check near defaults (center) first to secure a baseline.

### [the-dual-space/pysampling](../../analyses/the-dual-space__pysampling.md)

- Evidence: [src/pysampling/algorithms/lhs.py · LatinHypercubeSampling](https://github.com/the-dual-space/pysampling/blob/e509d965bc01fdca76443475c8c714e09ee55817/src/pysampling/algorithms/lhs.py)
- Effect: claim: Better than random and usually than Sobol in both spacing and discrepancy (docs claim); source: src/pysampling/algorithms/lhs.py; conditions: criterion=maxmin, n_iter=20
- Use in training: In HPO and initial-condition pool (ic-pool) construction, draw initial candidates before expensive evaluation with maximin LHS and avoid existing points with Xp for additions.
- Pitfalls: Riesz maximizes the minimum distance but its 1D projections collapse, which is bad for discrepancy (stated in the docs)

```
``Xp`` is an optional ``(m, n_dim)`` array of existing points to keep the new
sample *away* from: under ``criterion="maxmin"`` the maximized minimum distance
spans both the new points and their distance to ``Xp``
```

