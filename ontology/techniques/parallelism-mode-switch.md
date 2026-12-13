# Choose serial / multithreading / multiprocessing / cluster (slurm, etc.), determinism only in serial (`parallelism-mode-switch`)

- Category: `cpu-parallel`
- Bottleneck: `load-imbalance`, `memory-capacity`
- Repositories: 1

Also known as: Choice of serial / multithreading / multiprocessing / cluster (slurm etc.); determinism only in serial

## Cases

### [astroautomata/PySR](../../analyses/astroautomata__PySR.md)

- Evidence: [pysr/sr.py · parallelism, procs, cluster_manager, heap_size_hint_in_bytes, worker_timeout](https://github.com/astroautomata/PySR/blob/a306393b1888d72fefab6c44b8ba3246a7c8fa67/pysr/sr.py)
- Use in training: Run search experiments with thread/process parallelism and reproducibility checks separately with serial + fixed seed.
- Pitfalls: Multiprocessing gives each process its own Julia heap -> tune GC pressure with heap_size_hint
- Pitfalls: Parallel runs are nondeterministic

```
deterministic : Make a PySR search give the same result every run.
To use this, you must turn off parallelism (with parallelism="serial")
```

