# Sample surrogate-env reset initial states randomly from a real data buffer (`reset-from-buffer`)

- Category: `training-loop`
- Bottleneck: `sample-efficiency`
- Repositories: 1

Also known as: Draw the surrogate-environment reset initial state at random from the real-data buffer

## Cases

### [nzolman/sindy-rl](../../analyses/nzolman__sindy-rl.md)

- Evidence: [sindy_rl/env.py · BaseSurrogateEnv.reset (reset_from_buffer)](https://github.com/nzolman/sindy-rl/blob/4b06a25f4175eb33c90f8c90a6c87dd14b81d8b4/sindy_rl/env.py)
- Use in training: Start surrogate-model rollouts from actually visited states to avoid model-extrapolation regions.
- Pitfalls: States outside the buffer distribution are unreliable for the surrogate - a device to start within the data distribution

```
buffer_obs = np.concatenate(self.buffer_dict['x'])
buffer_idx = np.random.choice(len(buffer_obs))
self.obs = buffer_obs[buffer_idx]
```

