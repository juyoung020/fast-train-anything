# Reduce unknowns with structural transforms (alias elimination, tearing, index reduction) before codegen (`structural-tearing-alias-elimination`)

- Category: `problem-structure`
- Bottleneck: `algorithmic-complexity`, `iteration-count`
- Repositories: 1

Also known as: Reduce the number of unknowns with structural transformations (alias elimination, tearing, index reduction) then generate code

## Cases

### [SciML/ModelingToolkit.jl](../../analyses/SciML__ModelingToolkit.jl.md)

- Evidence: [src/structural_transformation/symbolics_tearing.jl · LinearBlockTearing](https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/src/structural_transformation/symbolics_tearing.jl), [src/systems/alias_elimination.jl · alias_elimination](https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/src/systems/alias_elimination.jl), [src/structural_transformation/pantelides.jl · pantelides!](https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/src/structural_transformation/pantelides.jl)
- Use in training: When using a physics simulation as a training environment, do not integrate the DAE as is; reduce the state count with structural transformation to an ODE and code-generate its RHS to lower step cost.
- Pitfalls: Tearing a large linear SCC makes the recurrence's condition number worsen exponentially with block size -> LinearBlockTearing does not solve large linear blocks and hands them as they are to the nonlinear solver

```
# every strongly connected component with more than `max_linear_scc_tearing`
# equations, all of which are linear ... is left untorn. Tearing such a block
# ... conditioning degrades exponentially with the block size
```

