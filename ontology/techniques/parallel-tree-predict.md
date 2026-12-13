# Per-tree random forest prediction thread-parallel (sharedmem) (`parallel-tree-predict`)

- Category: `cpu-parallel`
- Bottleneck: `python-overhead`
- Repositories: 1

Also known as: Thread-parallel (sharedmem) per-tree predictions of a random forest

## Cases

### [automl/SMAC3](../../analyses/automl__SMAC3.md)

- Evidence: [smac/model/random_forest/random_forest.py · all_trees_pred / predict_marginalized_over_instances_batch](https://github.com/automl/SMAC3/blob/841488796a82944b7c753c62eec3dfb74f72585e/smac/model/random_forest/random_forest.py)
- Use in training: Compute mean and variance (across trees) of tree-ensemble surrogates in parallel to speed acquisition evaluation.

```
n_jobs, _, _ = _partition_estimators(self.n_estimators, self.n_jobs)
Parallel(n_jobs=n_jobs, verbose=self.verbose, require="sharedmem")(...)
```

