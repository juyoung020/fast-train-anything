# Curriculum linearly increasing training rollout length T (T -> T-max, reached at curriculum-frac) (`rollout-length-curriculum`)

- Category: `training-loop`
- Bottleneck: `numerical-drift`, `sample-efficiency`
- Repositories: 1

Also known as: Curriculum that linearly increases training rollout length T (T → T-max, reached at curriculum-frac)

## Cases

### [clementdumeril/WingJEPA](../../analyses/clementdumeril__WingJEPA.md)

- Evidence: [scripts/train_a.py · horizon curriculum (a.T + (T_max - a.T) * x)](https://github.com/clementdumeril/WingJEPA/blob/7a9cce253e5ba1fa8e6eb792a4878aa6e285c7b1/scripts/train_a.py)
- Effect: claim: 3 s position error 15.5 m → 3.6 m (latent model, T=1 → T=20); source: README.md; conditions: 200 flights of out-of-range airframes, mean of 3 seeds
- Use in training: When doing RL with a learned sim/world model, train with multi-step rollout losses to reduce compounding model error.
- Pitfalls: One-step error is nearly independent of T — rollout training teaches stability on its own predictions

```
x = min(1.0, step / max(1, a.curriculum_frac * steps))
return int(round(a.T + (T_max - a.T) * x))
```

