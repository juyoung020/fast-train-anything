# Auto-detect full RHS / full mass matrix / minimal mass matrix forms; numeric solve via numpy/scipy/user function (`mass-matrix-form-selection`)

- Category: `algo-selection`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Automatically distinguish three forms - full right-hand side / full mass matrix / minimal mass matrix - with the numerical solve by numpy/scipy/a user function

## Cases

### [pydy/pydy](../../analyses/pydy__pydy.md)

- Evidence: [pydy/codegen/ode_function_generators.py · ODEFunctionGenerator._deduce_system_type ('full rhs' | 'full mass matrix' | 'min mass matrix')](https://github.com/pydy/pydy/blob/401afb3ef036bb6ee778de51c2e3a2935512fe95/pydy/codegen/ode_function_generators.py)
- Use in training: If the kinematic equations are simple, shrink the linear-system size with the minimal mass-matrix form.

