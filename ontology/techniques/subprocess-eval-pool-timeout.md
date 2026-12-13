# Run N evaluations concurrently as separate processes with machinefile core distribution; kill on timeout and keep the folder (`subprocess-eval-pool-timeout`)

- Category: `cpu-parallel`
- Bottleneck: `load-imbalance`, `tail-latency`
- Repositories: 1

Also known as: Run N evaluations concurrently as independent processes, distribute cores by machine file, and kill on timeout while preserving the folder

## Cases

### [nasa/GlennOPT](../../analyses/nasa__GlennOPT.md)

- Evidence: [glennopt/base/optimizer.py · Optimizer.evaluate_population](https://github.com/nasa/GlennOPT/blob/16acf43af875dac03cf64c2947d173e952546f39/glennopt/base/optimizer.py), [glennopt/helpers/parallel_settings.py · parallel_settings](https://github.com/nasa/GlennOPT/blob/16acf43af875dac03cf64c2947d173e952546f39/glennopt/helpers/parallel_settings.py)
- Use in training: Cut the tail latency of long evaluations (sim and training runs) with a time cap and record them as failures.
- Pitfalls: Calls sleep(0.1) per running process, so polling delay is proportional to the number of concurrent runs
- Pitfalls: Launched with stdout=PIPE and not read while running, so heavy output risks filling the pipe and hanging (inferred)

```
while (len(pid_list)==n_evalulations): # Pause any new executions once we reach maximum
    if self.__check_process_running__(p):
        time.sleep(0.1)
        if (time.perf_counter() - start_time)/60 > self.parallel_settings.execution_timeout:
            os.kill(pid, signal.SIGTERM)
```

