# Decompose RHS into linear A·x + quadratic xᵀBx + remainder C and feed IMEX/splitting integrators (`semilinear-split-codegen`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Decompose the RHS into linear A·x + quadratic xᵀBx + remainder C and pass to IMEX/splitting integrators

## Cases

### [SciML/ModelingToolkit.jl](../../analyses/SciML__ModelingToolkit.jl.md)

- Evidence: [src/systems/codegen.jl · calculate_semiquadratic_form](https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/src/systems/codegen.jl), [src/problems/semilinearodeproblem.jl · SemilinearODEProblem](https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/src/problems/semilinearodeproblem.jl)
- Use in training: Use splitting integration that treats only the linear stiff part implicitly and the nonlinear part explicitly, allowing a large dt and fewer sim steps.
- Pitfalls: A and B go in as constant-matrix parameters and a DiffCache as an extra parameter - a PreallocationTools cache is needed to use with AD

```
# row_i(A) x + x^T B_i x + C_i
A, B, x2, C = semiquadratic_form(rhss, dvs)
```

