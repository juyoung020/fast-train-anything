# Replace max/min with smooth approximations for continuous gradients (`smooth-max-min-approximation`)

- Category: `gradient-based`
- Bottleneck: `iteration-count`
- Repositories: 1

Also known as: Replace max/min with smooth approximations so gradients are continuous

## Cases

### [turbo-sim/turboflow](../../analyses/turbo-sim__turboflow.md)

- Evidence: [turboflow/math.py · smooth_maximum](https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/turboflow/math.py)
- Use in training: Use when putting max/min/clip of rewards, constraints and physics models into differentiable sims or gradient-based optimization
- Pitfalls: If alpha is small the value differs from the original max (accuracy-smoothness trade-off)

```
if method == "logsumexp": return _smooth_max_logsumexp(x, np.abs(alpha), axis=0)
elif method == "boltzmann": return _smooth_max_boltzmann(x, np.abs(alpha), axis=0)
elif method == "p-norm": return _smooth_max_pnorm(x, np.abs(alpha), axis=0)
```

