# Simplify actuators to a first-order filter: 0.9·previous + 0.1·command (`first-order-actuator-filter`)

- Category: `model-reduction`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: Simplify the actuator to a first-order filter 0.9*previous + 0.1*command

## Cases

### [xuecy22/NeuralPlane](../../analyses/xuecy22__NeuralPlane.md)

- Evidence: [envs/models/F16_model.py · F16Model.update](https://github.com/xuecy22/NeuralPlane/blob/29e67605c5338d5170a3a927c47d18c125a02590/envs/models/F16_model.py)
- Use in training: When simplifying engine and servo dynamics to a first-order lag in a training environment, make the coefficient a function of dt.
- Pitfalls: The filter coefficient is fixed regardless of dt - changing dt changes the time constant

```
T = 0.9 * self.u[:, 0].reshape(-1, 1) + 0.1 * action[:, 0].reshape(-1, 1) * 0.225 * 76300 / 0.3048
```

