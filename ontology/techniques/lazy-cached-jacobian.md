# Compute only the needed J[i,j] and reuse per (output, input) pair (`lazy-cached-jacobian`)

- Category: `differentiation`
- Bottleneck: `memory-capacity`, `wallclock-eval-cost`
- Repositories: 1

## Cases

### [lululxvi/deepxde](../../analyses/lululxvi__deepxde.md)

- Evidence: [deepxde/gradients/jacobian.py · Jacobian / Jacobians.__call__](https://github.com/lululxvi/deepxde/blob/01a6e087953a2587313c42b4805a0ddcd42df1b5/deepxde/gradients/jacobian.py)
- Use in training: When several PDE residual/physics loss terms use the same first derivative, compute it once to shrink the backward graph.
- Pitfalls: PyTorch must clear the cache (self.Js) every iteration to avoid memory leaks (code comment)

```
It is lazy evaluation, i.e., it only computes J[i, j] when needed.
For the (output, input) pair that has been computed before, it will reuse the previous instance
```

