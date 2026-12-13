# Auto-generate multibody constraint Jacobians with JAX jacfwd/jacrev (`ad-constraint-jacobians`)

- Category: `differentiation`
- Bottleneck: `correctness-risk`, `developer-time`
- Repositories: 1

## Cases

### [ImperialCollegeLondon/sharpy](../../analyses/ImperialCollegeLondon__sharpy.md)

- Evidence: [sharpy/structure/utils/lagrangeconstraintsjax.py · Constraint.__init__ (jacobian_method forward/reverse)](https://github.com/ImperialCollegeLondon/sharpy/blob/3659903672484356ce56d73c727c74b7f629b900/sharpy/structure/utils/lagrangeconstraintsjax.py), [sharpy/solvers/nonlineardynamicmultibodyjax.py · NonLinearDynamicMultibodyJAX](https://github.com/ImperialCollegeLondon/sharpy/blob/3659903672484356ce56d73c727c74b7f629b900/sharpy/solvers/nonlineardynamicmultibodyjax.py)
- Use in training: Replace hand-derived constraint Jacobians with AD to cut dev time and bugs when adding new constraints.
- Pitfalls: comment: currently only forward seems to work. Final linear system uses np.linalg.solve (dense)

```
match data.settings['jacobian_method']:
    case 'forward': self.jac_func = jax.jacfwd
    case 'reverse': self.jac_func = jax.jacrev
```

