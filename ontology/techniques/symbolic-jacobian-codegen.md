# Generate code for symbolic analytic Jacobians + sparsity pattern (pattern taken directly from the tearing graph) (`symbolic-jacobian-codegen`)

- Category: `codegen`
- Bottleneck: `algorithmic-complexity`, `correctness-risk`, `wallclock-eval-cost`
- Repositories: 2

Also known as: Generate code after symbolically differentiating the state and input Jacobians / Generate symbolic analytic Jacobian + sparsity pattern as code (pattern directly from the tearing graph)

## Cases

### [SciML/ModelingToolkit.jl](../../analyses/SciML__ModelingToolkit.jl.md)

- Evidence: [src/systems/codegen.jl · MTKBase.torn_system_jacobian_sparsity](https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/src/systems/codegen.jl), [lib/ModelingToolkitBase/src/systems/codegen.jl · jacobian_sparsity / generate_jacobian (W_sparsity, jac_prototype.nzval)](https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/lib/ModelingToolkitBase/src/systems/codegen.jl), [docs/src/examples/sparse_jacobians.md · ODEProblem(sys, ...; jac = true, sparse = true)](https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/docs/src/examples/sparse_jacobians.md)
- Use in training: In sims that implicitly integrate stiff dynamics, pass the generated sparse analytic Jacobian instead of a finite-difference Jacobian to cut Newton iteration cost.
- Pitfalls: If additional_passes change equations after tearing, graph and equation count mismatch, so pattern computation is abandoned and falls back to Symbolics.jacobian_sparsity (neqs check)
- Pitfalls: The iip Jacobian writes directly to jac_prototype.nzval - the pattern must equal W_sparsity

```
for ieq in 1:neqs
    for ivar in 𝑠neighbors(graph, ieq)
        nivar = get(var2idx, ivar, 0)
        nivar == 0 && continue
        push!(I, ieq); push!(J, nivar)
return sparse(I, J, true, neqs, neqs)
```

### [simupy/simupy](../../analyses/simupy__simupy.md)

- Evidence: [simupy/systems/symbolic.py · update_state_jacobian_function / update_input_jacobian_function](https://github.com/simupy/simupy/blob/1c2c43af5d2363b8e85628a0681d2598ee00dd00/simupy/systems/symbolic.py)
- Use in training: Get the Jacobians needed for linearization (LQR, equilibrium points) and implicit integration from generated code instead of numerical differences

