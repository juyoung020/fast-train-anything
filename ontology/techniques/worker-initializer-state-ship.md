# Process pool worker initializer deserializes the heavy linter object once with dill into a global; work units (files) send only paths (`worker-initializer-state-ship`)

- Category: `cpu-parallel`
- Bottleneck: `python-overhead`, `serialization`
- Repositories: 1

Also known as: In the process-pool worker initializer, deserialize the heavy linter object once with dill and keep it global, sending only paths per unit of work (file) - results return only messages, stats and map data, with per-checker reduce in the parent

## Cases

### [pylint-dev/pylint](../../analyses/pylint-dev__pylint.md)

- Evidence: [pylint/lint/parallel.py · _worker_initialize / _worker_check_single_file / check_parallel (ProcessPoolExecutor(initializer=..., initargs=(dill.dumps(linter),)))](https://github.com/pylint-dev/pylint/blob/5152cda3daf7457accbda6e399debfb10d911376/pylint/lint/parallel.py), [pylint/lint/parallel.py · _merge_mapreduce_data (checker.reduce_map_data)](https://github.com/pylint-dev/pylint/blob/5152cda3daf7457accbda6e399debfb10d911376/pylint/lint/parallel.py)
- Use in training: Send policy and environment settings to rollout and evaluation workers once via an initializer and pass only seeds and indices per job, receiving results as small stats and merging in the parent
- Pitfalls: Work is split per file, so cross-file analyses (duplicate code, etc.) must implement get_map_data/reduce_map_data to be correct in parallel too
- Pitfalls: Dynamic plugins must be reloaded in the workers (load_plugin_modules after _deregister_checkers)

```
with ProcessPoolExecutor(
    max_workers=jobs, initializer=initializer, initargs=(dill.dumps(linter),)
) as executor:
    ...
    ) in executor.map(_worker_check_single_file, files):
```

