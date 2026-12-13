# Split a nonlinear system into strongly connected component (SCC) blocks and solve sequentially (`scc-block-nonlinear-solve`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`, `ill-conditioning`
- Repositories: 1

## Cases

### [SciML/ModelingToolkit.jl](../../analyses/SciML__ModelingToolkit.jl.md)

- Evidence: [src/problems/sccnonlinearproblem.jl · CacheWriter / subset_system](https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/src/problems/sccnonlinearproblem.jl)
- Use in training: When doing initialization, trim and steady-state solves at every episode reset, solve with several small blocks instead of one large Newton to cut reset cost.
- Pitfalls: Later blocks use earlier blocks' solutions, so extra code copying into cache buffers (p.caches) is generated - if blocks are very small the overhead may exceed the gain (inferred)

```
# Subset a system to have only the given unknowns `vscc` and equations `escc`.
# available_vars: variables precomputed ... useful for SCC decomposition.
```

