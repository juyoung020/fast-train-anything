# make_hvp: reuse one forward trace for multiple Hessian-vector products at the same point (`hvp-forward-cache`)

- Category: `differentiation`
- Bottleneck: `wallclock-eval-cost`
- Repositories: 1

Also known as: make_hvp — reuse one forward trace for multiple Hessian-vector products at the same point

## Cases

### [HIPS/autograd](../../analyses/HIPS__autograd.md)

- Evidence: [autograd/differential_operators.py · make_hvp / hessian_tensor_product](https://github.com/HIPS/autograd/blob/0d32db035f6f35d10030299379259d4316644d04/autograd/differential_operators.py)
- Effect: claim: about 4x the time of the original function per vector; source: autograd/differential_operators.py; conditions: hessian_tensor_product docstring
- Use in training: In CG/Newton-type optimizers (TRPO natural gradient etc.) that call HVP many times at the same point, trace forward only once.
- Pitfalls: hessian(fun) builds the full matrix via jacobian(jacobian) — use only HVP at large dimension

```
"""Builds a function for evaluating the Hessian-vector product at a point,
which may be useful when evaluating many Hessian-vector products at the same
point while caching the results of the forward pass."""
return _make_vjp(grad(fun), x)
```

