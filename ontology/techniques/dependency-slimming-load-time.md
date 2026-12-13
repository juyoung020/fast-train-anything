# Halve load time by pruning re-exported dependencies (`dependency-slimming-load-time`)

- Category: `jit-compilation`
- Bottleneck: `developer-time`, `recompilation`
- Repositories: 1

Also known as: Halve load time by trimming re-exported dependencies

## Cases

### [SciML/DifferentialEquations.jl](../../analyses/SciML__DifferentialEquations.jl.md)

- Evidence: [NEWS.md · Breaking Changes in v7.0](https://github.com/SciML/DifferentialEquations.jl/blob/315408726434ae798ed778f76f15b143adccbda5/NEWS.md)
- Effect: claim: Dependencies and using time about halved; source: NEWS.md; conditions: v7.0
- Use in training: In training pipelines that launch many worker processes, import cost multiplies, so load only the needed sub-packages.
- Pitfalls: Breaking compatibility - users must now do using ParameterizedFunctions separately

