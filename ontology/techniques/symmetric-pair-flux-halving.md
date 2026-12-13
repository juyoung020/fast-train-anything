# Symmetric two-point flux: compute half the pairs and skip the diagonal (`symmetric-pair-flux-halving`)

- Category: `problem-structure`
- Bottleneck: `compute-bound`
- Repositories: 1

Also known as: Compute only half with a symmetric two-point flux + skip the diagonal

## Cases

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- Evidence: [src/solvers/dgsem_tree/dg_2d.jl · flux_differencing_kernel!](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dgsem_tree/dg_2d.jl)
- Use in training: Compute pairwise interactions (collisions, attraction, relative observation) once by symmetry and apply to both sides

```
# All diagonal entries of `derivative_split` are zero. ... we use the symmetry
# of the `volume_flux` to save half of the possible two-point flux computations.
for ii in (i + 1):nnodes(dg)
    flux1 = volume_flux(u_node, u_node_ii, 1, equations)
    multiply_add_to_node_vars!(du, alpha * derivative_split[i, ii], flux1, ..., i, j, element)
    multiply_add_to_node_vars!(du, alpha * derivative_split[ii, i], flux1, ..., ii, j, element)
```

