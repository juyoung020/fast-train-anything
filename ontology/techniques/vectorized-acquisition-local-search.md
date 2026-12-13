# Optimize the acquisition with vectorized strategies (Eagle/random) + jax.lax.fori_loop in one jit (proposal batch 25, up to 75,000 evals) (`vectorized-acquisition-local-search`)

- Category: `vectorization`
- Bottleneck: `launch-overhead`, `python-overhead`
- Repositories: 2

Also known as: Acquisition optimization via vectorized strategies (Eagle/random) + jax.lax.fori_loop in one jit (proposal batch 25, up to 75,000 evals) / Gather neighbors from multiple local searches and evaluate the acquisition function on them in one batch

## Cases

### [automl/SMAC3](../../analyses/automl__SMAC3.md)

- Evidence: [smac/acquisition/maximizer/local_search.py · LocalSearch._search (vectorization_min_obtain=2, vectorization_max_obtain=64)](https://github.com/automl/SMAC3/blob/841488796a82944b7c753c62eec3dfb74f72585e/smac/acquisition/maximizer/local_search.py)
- Use in training: For acquisition maximization over a surrogate, batch candidates to cut model predict calls (less Python overhead).
- Pitfalls: Neighbors per batch adapt from 2 to 64. Too large evaluates neighbors that cannot improve

```
# Set up additional variables required to do vectorized local search
obtain_n = [self._vectorization_min_obtain] * num_candidates
```

### [google/vizier](../../analyses/google__vizier.md)

- Evidence: [vizier/_src/algorithms/optimizers/vectorized_base.py · VectorizedOptimizer.__call__](https://github.com/google/vizier/blob/e2831ef6b072508e2943fee447198cc7dc7b57a9/vizier/_src/algorithms/optimizers/vectorized_base.py), [vizier/_src/algorithms/optimizers/eagle_strategy.py · VectorizedEagleStrategy](https://github.com/google/vizier/blob/e2831ef6b072508e2943fee447198cc7dc7b57a9/vizier/_src/algorithms/optimizers/eagle_strategy.py)
- Use in training: Run the whole search loop over the surrogate model on device in one jit, no host round trips.
- Pitfalls: use_fori=False uses Python for; good for debugging but slow
- Pitfalls: max_duration stopping only meaningful in Python loops (fori has fixed iterations)

```
new_features = self.strategy.suggest(suggest_seed, state=state, n_parallel=parallel_dim)
new_rewards = eval_score_fn(new_features)
new_state = self.strategy.update(update_seed, state, new_features, new_rewards)
if self.use_fori: _, best_results, _ = jax.lax.fori_loop(...)
```

