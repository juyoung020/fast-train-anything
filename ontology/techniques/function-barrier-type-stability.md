# Type stability via Julia function barriers (`function-barrier-type-stability`)

- Category: `jit-compilation`
- Bottleneck: `python-overhead`
- Repositories: 1

Also known as: Ensure type stability with Julia function barriers

## Cases

### [jump-dev/MultiObjectiveAlgorithms.jl](../../analyses/jump-dev__MultiObjectiveAlgorithms.jl.md)

- Evidence: [src/algorithms/TambyVanderpooten.jl · minimize_multiobjective! → _minimize_multiobjective!](https://github.com/jump-dev/MultiObjectiveAlgorithms.jl/blob/5a03dbf8605614efca19a9cd63b02132b06523d1/src/algorithms/TambyVanderpooten.jl)
- Use in training: In Julia sim/training code, pass abstract-typed fields as arguments so inner functions specialize on concrete types.

```
# To ensure the type stability of `.inner` and `.f`, we use a function barrier.
```

