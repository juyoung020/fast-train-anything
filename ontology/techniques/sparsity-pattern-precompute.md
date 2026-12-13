# Prebuild Jacobian and inertia sparsity patterns from element connectivity and reuse them (`sparsity-pattern-precompute`)

- Category: `sparsity`
- Bottleneck: `algorithmic-complexity`, `memory-capacity`
- Repositories: 1

Also known as: Prebuild and reuse sparse Jacobian/inertia patterns from element connectivity

## Cases

### [luizpancini/AeroBeams.jl](../../analyses/luizpancini__AeroBeams.jl.md)

- Evidence: [src/Problem.jl · initialize_jacobian_sparsity_pattern / initialize_inertia_sparsity_pattern](https://github.com/luizpancini/AeroBeams.jl/blob/285efa818b70a610ab5d2fcfbece14340ec4bb72/src/Problem.jl)
- Use in training: If the Jacobian structure of an implicit integration step is fixed, build the sparsity pattern once and only fill values

