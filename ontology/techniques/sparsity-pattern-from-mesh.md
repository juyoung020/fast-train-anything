# Build the Jacobian sparsity pattern directly from mesh adjacency and pass it as jac_prototype (`sparsity-pattern-from-mesh`)

- Category: `linear-algebra`
- Bottleneck: `algorithmic-complexity`, `memory-capacity`
- Repositories: 2

Also known as: Build the Jacobian sparsity pattern directly from mesh neighbor relations and pass it as jac_prototype / Preallocate the tridiagonal Jacobian pattern by nnz count and pass it as jac_prototype

## Cases

### [SciML/FiniteVolumeMethod.jl](../../analyses/SciML__FiniteVolumeMethod.jl.md)

- Evidence: [src/solve.jl · jacobian_sparsity](https://github.com/SciML/FiniteVolumeMethod.jl/blob/c763fd3f7d1ada547265ed1484e128c2537cd6de/src/solve.jl)
- Use in training: In sims with implicit integration or Newton solves, pass the sparsity pattern by structure to cut cost through finite-difference/AD Jacobian coloring.
- Pitfalls: Coupled systems (N variables) fill the whole N x N node block - dense blocks even when variable coupling is weak

```
sizehint!(I, 6n) # points have, on average, six neighbours in a DelaunayTriangulation
for j in get_neighbours(tri, i) ... push!(I, i); push!(J, j)
return sparse(I, J, V)
```

### [SciML/FiniteVolumeMethod1D.jl](../../analyses/SciML__FiniteVolumeMethod1D.jl.md)

- Evidence: [src/equations.jl · jacobian_sparsity](https://github.com/SciML/FiniteVolumeMethod1D.jl/blob/a6e46229a6f9263e4bb2fe26836c2d5106d45ec3/src/equations.jl), [src/solve.jl · SciMLBase.ODEProblem](https://github.com/SciML/FiniteVolumeMethod1D.jl/blob/a6e46229a6f9263e4bb2fe26836c2d5106d45ec3/src/solve.jl)
- Use in training: For 1D chain-structured sims (cables, pipes), pass the tridiagonal pattern so implicit solvers use an O(n) solve.

```
num_nnz = 3(length(pts) - 2) + 4 # 3 neighbours for each interior node, 2 from each boundary node
f = ODEFunction{true, S}(pde_odes!; jac_prototype = jac_prototype)
```

