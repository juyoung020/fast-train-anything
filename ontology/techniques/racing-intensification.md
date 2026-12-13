# Racing: compare challengers against the incumbent on N=1,2,4... doubling instances/seeds (`racing-intensification`)

- Category: `hyperparameter-optimization`
- Bottleneck: `measurement-error`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Racing - grow challengers' instances/seeds by doubling N=1,2,4... and compare against the incumbent

## Cases

### [automl/SMAC3](../../analyses/automl__SMAC3.md)

- Evidence: [smac/intensifier/intensifier.py · Intensifier.__iter__](https://github.com/automl/SMAC3/blob/841488796a82944b7c753c62eec3dfb74f72585e/smac/intensifier/intensifier.py)
- Use in training: When comparing noisy RL training results, drop bad configs after one seed and double seeds only for promising ones.
- Pitfalls: max_config_calls (default 3) caps incumbent evaluations; noisy RL needs more seeds to avoid a wrong incumbent

```
# Configs in the queue are evaluated on N=(N*2) instances if they might be better than the incumbents
self._queue.append((config, 1))
```

