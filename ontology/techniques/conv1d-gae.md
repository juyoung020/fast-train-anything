# Compute GAE with conv1d of a γλ geometric filter over the TD-error sequence (trajectory split, padding, truncating terms below threshold) (`conv1d-gae`)

- Category: `vectorization`
- Bottleneck: `launch-overhead`, `python-overhead`
- Repositories: 1

Also known as: Build a gamma-lambda geometric filter and compute GAE on the TD-error sequence with conv1d (trajectory splitting and padding, truncating terms below a threshold)

## Cases

### [pytorch/rl](../../analyses/pytorch__rl.md)

- Evidence: [torchrl/objectives/value/functional.py · _fast_vec_gae (_geom_series_like, _custom_conv1d, _split_and_pad_sequence)](https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/objectives/value/functional.py), [torchrl/objectives/value/utils.py · _custom_conv1d](https://github.com/pytorch/rl/blob/e53e12fc4f207b2b478d94f8f7bc019b87fb9ba7/torchrl/objectives/value/utils.py)
- Use in training: When removing the GAE loop using only PyTorch base ops without a custom kernel
- Pitfalls: Compute is O(T x filter length) - for long horizons or gamma-lambda near 1, sequential scan kernels (PufferLib, rl_games) are cheaper (inferred)
- Pitfalls: Trajectories are cut and padded by done, so a synchronization can occur at the mask-indexing step (advantage[mask])

```
td0 = reward + not_terminated * gamma * next_state_value - state_value
td0_flat, mask = _split_and_pad_sequence(td0, num_per_traj, return_mask=True)
gammalmbdas = _geom_series_like(td0_flat[0], gammalmbda, thr=thr)
advantage = _custom_conv1d(td0_flat.unsqueeze(1), gammalmbdas)
```

