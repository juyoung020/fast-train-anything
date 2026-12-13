# Poll remote envs non-blocking, process only ready ones, short sleep when none are ready (`async-nonblocking-env-polling`)

- Category: `async-pipelining`
- Bottleneck: `load-imbalance`, `straggler`
- Repositories: 1

Also known as: Poll remote environments non-blockingly and process only the ready ones, sleeping briefly if none are ready

## Cases

### [tensorforce/tensorforce](../../analyses/tensorforce__tensorforce.md)

- Evidence: [tensorforce/execution/runner.py · continue if receive_execute() is None; time.sleep(num_sleep_secs=0.001) when no_environment_ready](https://github.com/tensorforce/tensorforce/blob/b05defa283d8054d3165740c74c6604aa38c81d4/tensorforce/execution/runner.py)
- Use in training: For remote sims with differing step times (CFD, etc.), proceed with the ready ones without waiting for slow environments.
- Pitfalls: Sleep polling has 1 ms granularity of latency - overhead for very fast environments

```
observation = self.environments[n].receive_execute()
if observation is None:
    self.terminals[n] = self.prev_terminals[n]
    continue
```

