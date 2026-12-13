# Accumulate episode return and length on device with done multiplicative masks (stats without Python callbacks) (`masked-episode-stats`)

- Category: `postprocessing-reduction`
- Bottleneck: `host-sync`, `postprocessing-cost`
- Repositories: 1

Also known as: Accumulate episode return/length on device with a done multiplicative mask (stats without Python callbacks)

## Cases

### [luchris429/purejaxrl](../../analyses/luchris429__purejaxrl.md)

- Evidence: [purejaxrl/wrappers.py · LogWrapper.step](https://github.com/luchris429/purejaxrl/blob/31756b197773a52db763fdbe6d635e4b46522a73/purejaxrl/wrappers.py)
- Use in training: Put logging stats in the env state, update inside jit, and output only once per update

```
episode_returns=new_episode_return * (1 - done),
returned_episode_returns=state.returned_episode_returns * (1 - done) + new_episode_return * done,
```

