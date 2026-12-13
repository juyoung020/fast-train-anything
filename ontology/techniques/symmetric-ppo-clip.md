# Symmetric PPO clip lower bound 1/(1+ε) instead of 1-ε (log space) (`symmetric-ppo-clip`)

- Category: `optimizer-design`
- Bottleneck: `sample-efficiency`
- Repositories: 1

Also known as: Set PPO clip lower bound symmetrically in log space as 1/(1+eps) instead of 1-eps

## Cases

### [alex-petrenko/sample-factory](../../analyses/alex-petrenko__sample-factory.md)

- Evidence: [sample_factory/algo/learning/learner.py · Learner._calculate_losses (clip_ratio_low = 1.0 / clip_ratio_high)](https://github.com/alex-petrenko/sample-factory/blob/cb3e914ce1134e98195e1daa247100b14c19ac74/sample_factory/algo/learning/learner.py)
- Use in training: Keeps the lower bound from going negative even with large clip values

```
clip_ratio_high = 1.0 + self.cfg.ppo_clip_ratio  # e.g. 1.1
# this still works with e.g. clip_ratio = 2, while PPO's 1-r would give negative ratio
clip_ratio_low = 1.0 / clip_ratio_high
```

