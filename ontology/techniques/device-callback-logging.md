# Inside jit loops send only metrics to host asynchronously via jax.debug.callback (`device-callback-logging`)

- Category: `postprocessing-reduction`
- Bottleneck: `host-sync`, `postprocessing-cost`
- Repositories: 1

Also known as: Send only metrics to the host asynchronously via jax.debug.callback inside the jit loop

## Cases

### [luchris429/purejaxrl](../../analyses/luchris429__purejaxrl.md)

- Evidence: [purejaxrl/ppo.py · jax.debug.callback(callback, metric)](https://github.com/luchris429/purejaxrl/blob/31756b197773a52db763fdbe6d635e4b46522a73/purejaxrl/ppo.py)
- Use in training: When all training is under jit, handle logging via callbacks instead of pulling it out of the loop
- Pitfalls: Heavy work inside the callback (plotting, file writes) can delay training (estimate)

```
jax.debug.callback(callback, metric)
```

