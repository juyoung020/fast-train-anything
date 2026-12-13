# Poll completion at 1/10 of recent mean task time (clipped 1e-7 to 1 s): about 10% latency without busy waiting (`adaptive-poll-interval`)

- Category: `thread-sync-reduction`
- Bottleneck: `python-overhead`, `tail-latency`
- Repositories: 1

Also known as: Job-completion polling interval set to 1/10 of recent mean job time (clipped 1e-7 to 1 s) — about 10% latency without busy waiting

## Cases

### [facebookresearch/nevergrad](../../analyses/facebookresearch__nevergrad.md)

- Evidence: [nevergrad/common/tools.py · Sleeper._get_advised_sleep_duration](https://github.com/facebookresearch/nevergrad/blob/25945f4b5b2bf9e5e9c966104eb06673a59d4798/nevergrad/common/tools.py)
- Use in training: Let controller loops monitoring async eval/training workers avoid burning CPU while still picking up results promptly.

```
value = float(np.mean(self._queue))      # last 10 job times
return float(np.clip(value / self._num_waits, self._min, self._max))
```

