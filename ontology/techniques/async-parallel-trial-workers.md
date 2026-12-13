# n_jobs parallel trials + JournalFileBackend storage so processes share one study, max_total_trials cap (`async-parallel-trial-workers`)

- Category: `cpu-parallel`
- Bottleneck: `gpu-idle`, `load-imbalance`, `straggler`, `wallclock-eval-cost`
- Repositories: 5

Also known as: Multiprocess producer workers take indices from a shared queue and run them (Manager Lock, Event) / Parallel trials with an n_jobs thread pool + FIRST_COMPLETED waiting that fills only the freed slots / Submit trials asynchronously to dask workers, propose the next one on first completion / ask/tell steady-state parallelism — propose immediately as each job finishes (batch_mode=False), or wait for batches of n / n_jobs parallel trials + JournalFileBackend storage so multiple processes share one study, capped by max_total_trials

## Cases

### [DLR-RM/rl-baselines3-zoo](../../analyses/DLR-RM__rl-baselines3-zoo.md)

- Evidence: [rl_zoo3/exp_manager.py · optuna.storages.JournalStorage(JournalFileBackend) / study.optimize(n_jobs=...) / max_total_trials](https://github.com/DLR-RM/rl-baselines3-zoo/blob/d802099afb5ad62f75a0336e922416316162c07c/rl_zoo3/exp_manager.py)
- Use in training: Run distributed HPO from several terminals/nodes on the same journal file (no DB server needed).
- Pitfalls: Comment notes that with several workers up to (max_total_trials + worker count) trials may run

### [RocketPy-Team/RocketPy](../../analyses/RocketPy-Team__RocketPy.md)

- Evidence: [rocketpy/simulation/monte_carlo.py · __run_in_parallel (multiprocess.Process × n_workers, manager.Lock, _SimMonitor)](https://github.com/RocketPy-Team/RocketPy/blob/d703905101a7019ef54cc455af28d2dcff6b5dc2/rocketpy/simulation/monte_carlo.py)
- Use in training: Balance load by splitting sims of different lengths through a dynamic queue.
- Pitfalls: Minimum 2 workers, truncated when cpu_count is exceeded

### [automl/SMAC3](../../analyses/automl__SMAC3.md)

- Evidence: [smac/runner/dask_runner.py · DaskParallelRunner.submit_trial](https://github.com/automl/SMAC3/blob/841488796a82944b7c753c62eec3dfb74f72585e/smac/runner/dask_runner.py)
- Use in training: One worker per GPU, feed a new config to whichever worker finishes, eliminating waits among training trials of varying length.
- Pitfalls: Training data must be pre-scattered with dask scatter to avoid per-trial serialization cost

```
wait(self._pending_trials, return_when="FIRST_COMPLETED")
trial = self._client.submit(self._single_worker.run_wrapper, trial_info=trial_info, **dask_data_to_scatter)
```

### [facebookresearch/nevergrad](../../analyses/facebookresearch__nevergrad.md)

- Evidence: [nevergrad/optimization/base.py · Optimizer.minimize](https://github.com/facebookresearch/nevergrad/blob/25945f4b5b2bf9e5e9c966104eb06673a59d4798/nevergrad/optimization/base.py)
- Use in training: Keep workers busy with sim evaluations of varying length.
- Pitfalls: Constraint-violation function evaluations are not parallelized (code TODO comment)
- Pitfalls: docstring: for evaluation (benchmark) purposes batch_mode=True is better (reproducibility)

```
if not batch_mode or not self._running_jobs:
    new_sugg = max(0, min(remaining_budget, self.num_workers - len(self._running_jobs)))
    for _ in range(new_sugg):
        args = self.ask()
        self._running_jobs.append((args, executor.submit(objective_function, *args.args, **args.kwargs)))
```

### [optuna/optuna](../../analyses/optuna__optuna.md)

- Evidence: [optuna/study/_optimize.py · _optimize](https://github.com/optuna/optuna/blob/9fa7c90e431008144a828c90b4e09c5a347df06e/optuna/study/_optimize.py)
- Use in training: Put a new trial into every free slot immediately instead of waiting per batch for training trials of uneven length.
- Pitfalls: Being threads, a Python objective is bound by the GIL - meaningful only for GPU/external-process training calls, otherwise share the storage across processes and nodes
- Pitfalls: gc_after_trial runs gc.collect per trial - counters memory leaks but costs time

```
with ThreadPoolExecutor(max_workers=n_jobs) as executor:
    if len(futures) >= n_jobs:
        completed, futures = wait(futures, return_when=FIRST_COMPLETED)
```

