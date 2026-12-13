# Auto-detect from the environment whether multiprocess execution is possible and beneficial, off by default (`parallel-mode-availability-check`)

- Category: `cpu-parallel`
- Bottleneck: `communication`, `serialization`
- Repositories: 1

Also known as: Automatically judge from the environment whether multiprocess execution is possible/beneficial, disabled by default

## Cases

### [WassimTenachi/PhySO](../../analyses/WassimTenachi__PhySO.md)

- Evidence: [physo/physym/batch_execute.py · ParallelExeAvailability / BatchExecution](https://github.com/WassimTenachi/PhySO/blob/bfbfa88d5def09d3d0cd47f3e2252b5a25836721/physo/physym/batch_execute.py)
- Use in training: For small jobs the communication cost of process parallelism outweighs the gain, so turn it on only after measuring.
- Pitfalls: Parallel mode is unavailable or problematic with spawn + notebooks and CUDA torch installs

```
NB: Parallel execution is typically slower because of communication time (parallel_mode = False is recommended).
```

