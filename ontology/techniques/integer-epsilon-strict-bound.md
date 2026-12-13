# Turn strict inequalities on integer objectives into ε=1, upper bound at nadir+1 (`integer-epsilon-strict-bound`)

- Category: `problem-structure`
- Bottleneck: `correctness-risk`
- Repositories: 1

Also known as: Turn strict inequalities on integer objectives into epsilon=1 and cap at nadir+1

## Cases

### [jump-dev/MultiObjectiveAlgorithms.jl](../../analyses/jump-dev__MultiObjectiveAlgorithms.jl.md)

- Evidence: [src/algorithms/TambyVanderpooten.jl · _minimize_multiobjective!](https://github.com/jump-dev/MultiObjectiveAlgorithms.jl/blob/5a03dbf8605614efca19a9cd63b02132b06523d1/src/algorithms/TambyVanderpooten.jl)
- Use in training: For discrete targets (integer scores), exploit the structure to eliminate numeric epsilon tuning.
- Pitfalls: Holds only for integer objectives; using it on continuous objectives misses solutions

```
# Update the constraints y_i < u_i. Note that this is a strict
# equality. We use an ε of 1.0. This is also why we use yN+1 when
set = MOI.LessThan(Float64(u_i - 1))
```

