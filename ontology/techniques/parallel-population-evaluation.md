# Parallel individual evaluation with ga/gamultiobj UseParallel + parpool(128) (`parallel-population-evaluation`)

- Category: `cpu-parallel`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 2

Also known as: Evaluate individuals in parallel with ga/gamultiobj UseParallel + parpool(128) / Evaluate one generation's candidates concurrently in a process pool via ask-tell

## Cases

### [CMA-ES/pycma](../../analyses/CMA-ES__pycma.md)

- Evidence: [cma/optimization_tools.py · EvalParallel2.__call__](https://github.com/CMA-ES/pycma/blob/55da5265bf4ebb381a686619aa2cc58d65f08c52/cma/optimization_tools.py), [cma/interfaces.py · OOOptimizer.optimize(n_jobs=...)](https://github.com/CMA-ES/pycma/blob/55da5265bf4ebb381a686619aa2cc58d65f08c52/cma/interfaces.py)
- Use in training: In hyperparameter/reward-weight search where each candidate runs a short training/rollout, scatter the λ candidates from ask() to parallel workers and gather with tell().
- Pitfalls: If evaluation is cheap, inter-process serialization eats the gain. n_jobs=0 disables multiprocessing entirely
- Pitfalls: Reuse the pool with a with-block instead of creating it every generation

```
jobs = [self.pool.apply_async(fitness_function, (x,) + args)
        for x in solutions]
return [job.get(timeout) for job in jobs]
```

### [UCBCFD/AirDbM](../../analyses/UCBCFD__AirDbM.md)

- Evidence: [AirOptimizer.m · parpool(n_processors,'IdleTimeout', Inf) / optimoptions(... 'UseParallel',true)](https://github.com/UCBCFD/AirDbM/blob/8679960a76afed84999812170e445069f3a2b09f/AirOptimizer.m)
- Use in training: Evaluate black-box fitness concurrently with a process pool
- Pitfalls: PopulationSize 128 and 376 vs 128 workers - 376 is not a multiple of 128, so each generation leaves idle workers in the last batch (inferred: the last 120 of 3 batches)

