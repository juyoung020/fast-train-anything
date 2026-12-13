# Aggregate many constraints with an overflow-safe Kreisselmeier-Steinhauser smooth max (`ks-constraint-aggregation`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`, `ill-conditioning`
- Repositories: 1

Also known as: Aggregate many constraints with an overflow-safe Kreisselmeier-Steinhauser smooth maximum

## Cases

### [UIUC-ESDL/SPI2py](../../analyses/UIUC-ESDL__SPI2py.md)

- Evidence: [src/SPI2py/models/utilities/aggregation.py · kreisselmeier_steinhauser_max](https://github.com/UIUC-ESDL/SPI2py/blob/f0cf58413cee49140ca71bf166cdba02e1a57f4e/src/SPI2py/models/utilities/aggregation.py)
- Use in training: Bundle thousands of collision and distance constraints into one differentiable scalar so adjoint cost is independent of the constraint count
- Pitfalls: A large rho (default 100) is sharp but worsens conditioning, a small one is a conservative overestimate

```
max_constraint = jnp.max(constraints, axis=axis, keepdims=True)
shifted_constraints = constraints - max_constraint
ks = max_constraint + jnp.log(jnp.sum(jnp.exp(rho * shifted_constraints), ...)) / rho
```

