# Compute observations only when needed within substeps via per-observable update_interval, delay, buffer_size (`per-observable-update-interval`)

- Category: `training-loop`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Per-observation update_interval, delay, buffer_size compute observations only at needed substeps

## Cases

### [google-deepmind/dm_control](../../analyses/google-deepmind__dm_control.md)

- Evidence: [dm_control/composer/observation/updater.py · _EnabledObservable / Updater (update_schedule deque)](https://github.com/google-deepmind/dm_control/blob/21a9dec6f27944d357ac10dd67188de049e6ac70/dm_control/composer/observation/updater.py), [dm_control/composer/environment.py · Environment.step (_observation_updater.update)](https://github.com/google-deepmind/dm_control/blob/21a9dec6f27944d357ac10dd67188de049e6ac70/dm_control/composer/environment.py)
- Use in training: Emulate sensor latency/low-rate sensors while skipping unneeded observation compute

```
DEFAULT_BUFFER_SIZE = 1
DEFAULT_UPDATE_INTERVAL = 1
DEFAULT_DELAY = 0
```

