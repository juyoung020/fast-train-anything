# Accumulate tuning results (task hash → best schedule trace) in a JSON DB, reused on recompilation (`persistent-disk-result-cache`)

- Category: `data-pipeline`
- Bottleneck: `developer-time`, `preprocessing-cost`, `recompilation`, `wallclock-eval-cost`
- Repositories: 5

Also known as: Accumulate tuning results (task hash -> best schedule trace) in a JSON DB reused on recompilation / Cache expensive intermediate results to disk (pickle) keyed by input config hash, invalidated by a version string / Cache the interpolation result of 1,600 airfoils as a pickle / Memory/disk cache (keyed by argument hash) of immutable-object method results / Shorten rebuild time with a timing cache file of builder tactic measurements

## Cases

### [NVIDIA/TensorRT](../../analyses/NVIDIA__TensorRT.md)

- Evidence: [samples/trtexecCommon/sampleOptions.cpp · --timingCacheFile / --builderOptimizationLevel](https://github.com/NVIDIA/TensorRT/blob/249202464db09fcc17661af1c51a7f9c282e94cd/samples/trtexecCommon/sampleOptions.cpp)
- Use in training: Reuse the timing cache when periodically rebuilding engines during training (for evaluation)
- Pitfalls: Caches from a different GPU or TensorRT version are invalid

### [UCBCFD/AirDbM](../../analyses/UCBCFD__AirDbM.md)

- Evidence: [pyRunDbM/airfoil_io.py · load_airfoil_database_from_files (pickle_file_path = airfoil_pydb.pkl)](https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/pyRunDbM/airfoil_io.py)
- Use in training: Keep preprocessing results in a disk cache, but the effect is large only if a resident process reads it once
- Pitfalls: A new Python process per evaluation reads the entire 1,600-airfoil DB and uses only 12 - loaded every time even with the cache

### [apache/tvm](../../analyses/apache__tvm.md)

- Evidence: [src/s_tir/meta_schedule/database/json_database.cc · JSONDatabase](https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/src/s_tir/meta_schedule/database/json_database.cc), [src/s_tir/meta_schedule/database/ordered_union_database.cc · OrderedUnionDatabase](https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/src/s_tir/meta_schedule/database/ordered_union_database.cc)
- Use in training: Store kernel tuning results keyed by device and shape so restarts of training do not retune

### [jbussemaker/adsg-core](../../analyses/jbussemaker__adsg-core.md)

- Evidence: [adsg_core/optimization/assign_enc/matrix.py · MatrixGenSettings.get_cache_key](https://github.com/jbussemaker/adsg-core/blob/c8e01c2782c7f5cba8c622432f56c6019bab7474/adsg_core/optimization/assign_enc/matrix.py), [adsg_core/optimization/assign_enc/cache.py · get_cache_path](https://github.com/jbussemaker/adsg-core/blob/c8e01c2782c7f5cba8c622432f56c6019bab7474/adsg_core/optimization/assign_enc/cache.py), [adsg_core/func_cache.py · cached_function](https://github.com/jbussemaker/adsg-core/blob/c8e01c2782c7f5cba8c622432f56c6019bab7474/adsg_core/func_cache.py)
- Use in training: Disk-cache env preprocessing results (tables, encodings, meshes) by config hash so they are not rebuilt on every restart.
- Pitfalls: Python hash() is randomized per session, so pickle+md5 builds a cross-session stable key (slower, so an lru_cache layer sits on top)

```
cache_version = '2'  # Increment this if all existing caches should be invalidated
return hashlib.md5(cache_str.encode('utf-8')).hexdigest()
```

### [pymor/pymor](../../analyses/pymor__pymor.md)

- Evidence: [src/pymor/core/cache.py · CacheableObject / cached / DiskRegion](https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/core/cache.py)
- Use in training: Cache high-fidelity solutions for the same parameters on disk to remove recomputation on retraining and re-experiments.
- Pitfalls: The return value must depend only on the arguments and immutable state (ImmutableObject assumption) - internal mutable state gives a wrong cache

