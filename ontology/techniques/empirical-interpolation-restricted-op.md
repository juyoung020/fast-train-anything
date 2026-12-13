# Evaluate nonlinear operators only at EI-Greedy/DEIM interpolation points (`empirical-interpolation-restricted-op`)

- Category: `model-reduction`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Evaluate nonlinear operators in restricted form only at EI-Greedy/DEIM interpolation points

## Cases

### [pymor/pymor](../../analyses/pymor__pymor.md)

- Evidence: [src/pymor/algorithms/ei.py · ei_greedy](https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/algorithms/ei.py), [src/pymor/algorithms/ei.py · deim](https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/algorithms/ei.py), [src/pymor/operators/ei.py · EmpiricalInterpolatedOperator.apply](https://github.com/pymor/pymor/blob/f2318bdb0a050ff69b9283ff6daa5d98949887aa/src/pymor/operators/ei.py)
- Use in training: Build a surrogate environment that evaluates nonlinear physical terms (aerodynamics, contact) only at a few sample points.
- Pitfalls: If an operator has no restricted, it warns and evaluates the full operator (no speed gain)
- Pitfalls: Stops if an interpolation DOF is chosen twice (new_dof in interpolation_dofs)

```
self.restricted_operator, self.source_dofs = operator.restricted(interpolation_dofs)
...
U_dofs = NumpyVectorSpace.make_array(U.dofs(self.source_dofs))
AU = self.restricted_operator.apply(U_dofs, mu=mu)
```

