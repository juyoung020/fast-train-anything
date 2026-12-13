# For linear PDEs preassemble du/dt=Au+b as a MatrixOperator (no RHS function calls) (`linear-problem-matrix-operator`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`, `python-overhead`
- Repositories: 1

Also known as: For linear PDEs, pre-assemble du/dt=Au+b into a MatrixOperator (removing RHS function calls)

## Cases

### [SciML/FiniteVolumeMethod.jl](../../analyses/SciML__FiniteVolumeMethod.jl.md)

- Evidence: [src/specific_problems/diffusion_equation.jl · DiffusionEquation](https://github.com/SciML/FiniteVolumeMethod.jl/blob/c763fd3f7d1ada547265ed1484e128c2537cd6de/src/specific_problems/diffusion_equation.jl), [src/specific_problems/abstract_templates.jl · triangle_contributions! / boundary_edge_contributions!](https://github.com/SciML/FiniteVolumeMethod.jl/blob/c763fd3f7d1ada547265ed1484e128c2537cd6de/src/specific_problems/abstract_templates.jl)
- Use in training: If environment dynamics are linear (or have a linear part), assemble the matrix once to make the step a single SpMV. Absorb the affine term by appending 1 to the state.
- Pitfalls: An extra component is attached to the solution (sol[begin:end-1,:])
- Pitfalls: Assembles with a dense (n+1)² array then sparse() - memory O(n²) (a cautionary example)

```
Afull = zeros(n + 1, n + 1)
A = @views Afull[begin:(end - 1), begin:(end - 1)]
b = @views Afull[begin:(end - 1), end]
A_op = MatrixOperator(sparse(Afull))   # append 1 to u to absorb b into A
```

