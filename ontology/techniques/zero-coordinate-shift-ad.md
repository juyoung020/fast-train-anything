# ZCS: differentiate w.r.t. one scalar shift z instead of per coordinate to cut DeepONet derivative cost (`zero-coordinate-shift-ad`)

- Category: `differentiation`
- Bottleneck: `activation-memory`, `wallclock-eval-cost`
- Repositories: 1

Also known as: ZCS — differentiate with respect to a single scalar shift z instead of per coordinate, cutting DeepONet derivative cost

## Cases

### [lululxvi/deepxde](../../analyses/lululxvi__deepxde.md)

- Evidence: [deepxde/zcs/gradient.py · LazyGrad](https://github.com/lululxvi/deepxde/blob/01a6e087953a2587313c42b4805a0ddcd42df1b5/deepxde/zcs/gradient.py), [deepxde/zcs/__init__.py · Reference: https://arxiv.org/abs/2311.00860](https://github.com/lululxvi/deepxde/blob/01a6e087953a2587313c42b4805a0ddcd42df1b5/deepxde/zcs/__init__.py)
- Use in training: In function-batch x coordinate-batch Cartesian product structures (operator learning), obtain higher derivatives via dummy variables a, z instead of per-coordinate graphs to cut memory and time.
- Pitfalls: Only TF2/PyTorch/Paddle supported, not JAX (NotImplementedError)

```
omega = (u * self.a).sum()
# cached lower-order derivatives of omega
self.cached_omega_grads = {(0,) * self.n_dims: omega}
```

