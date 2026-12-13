# Resample each epoch by adding normal noise (default spacing/4) to uniform or Chebyshev points (`jittered-collocation-sampling`)

- Category: `training-loop`
- Bottleneck: `sample-efficiency`
- Repositories: 1

Also known as: Resample every epoch by adding normal noise (default spacing/4) to equally spaced and Chebyshev points

## Cases

### [NeuroDiffGym/neurodiffeq](../../analyses/NeuroDiffGym__neurodiffeq.md)

- Evidence: [neurodiffeq/generators.py · Generator1D (equally-spaced-noisy, chebyshev2-noisy)](https://github.com/NeuroDiffGym/neurodiffeq/blob/df47923878f39377bd45922a0654f79849488452/neurodiffeq/generators.py)
- Use in training: Keep the sample count small without overfitting to a fixed grid (same as jittering the initial-condition pool)

```
self.noise_std = ((t_max - t_min) / size) / 4.0
self.getter = lambda: torch.normal(mean=self.examples, std=self.noise_std)
```

