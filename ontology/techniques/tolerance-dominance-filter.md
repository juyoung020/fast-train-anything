# Remove practically identical solutions via atol-based dominance and sorting (`tolerance-dominance-filter`)

- Category: `multi-objective`
- Bottleneck: `correctness-risk`, `numerical-drift`
- Repositories: 1

Also known as: Remove effectively identical solutions via atol-based dominance checks and sorting

## Cases

### [jump-dev/MultiObjectiveAlgorithms.jl](../../analyses/jump-dev__MultiObjectiveAlgorithms.jl.md)

- Evidence: [src/MultiObjectiveAlgorithms.jl · filter_nondominated](https://github.com/jump-dev/MultiObjectiveAlgorithms.jl/blob/5a03dbf8605614efca19a9cd63b02132b06523d1/src/MultiObjectiveAlgorithms.jl), [src/MultiObjectiveAlgorithms.jl · _sort!](https://github.com/jump-dev/MultiObjectiveAlgorithms.jl/blob/5a03dbf8605614efca19a9cd63b02132b06523d1/src/MultiObjectiveAlgorithms.jl)
- Use in training: When storing/comparing multi-objective HPO results (Pareto sets), drop duplicates within tolerance and sort by rounded keys.
- Pitfalls: A HiGHS minor-version difference flipped a 22+eps sort and tests failed only on Linux (#181); round to atol digits before sorting

```
l, u = extrema(a.y - b.y)
# At least one element must be strictly better => l < -atol
return l < -atol && u <= atol
```

