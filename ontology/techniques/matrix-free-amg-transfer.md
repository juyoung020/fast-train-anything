# In AMG V-cycles skip building transfer operators P/R; per-aggregate restrict/broadcast (1/sqrt(w)), only coarse A in Int32 CSR (`matrix-free-amg-transfer`)

- Category: `linear-algebra`
- Bottleneck: `memory-bandwidth`, `memory-capacity`
- Repositories: 1

Also known as: In the AMG V-cycle, do per-aggregate restriction/broadcast (1/sqrt(w)) without forming the transfer operators P/R, with only the coarse A as Int32 CSR

## Cases

### [mberto79/XCALibre.jl](../../analyses/mberto79__XCALibre.jl.md)

- Evidence: [src/Solve/AMG/7_AMG_matrix_free_hierarchy.jl · aggregate_permutation, _amg_index_type](https://github.com/mberto79/XCALibre.jl/blob/e22f1a32f6fcf8812041c7fd0b5d740a855e6c45/src/Solve/AMG/7_AMG_matrix_free_hierarchy.jl), [src/Solve/AMG/8_AMG_matrix_free_refresh.jl · hierarchy update](https://github.com/mberto79/XCALibre.jl/blob/e22f1a32f6fcf8812041c7fd0b5d740a855e6c45/src/Solve/AMG/8_AMG_matrix_free_refresh.jl)
- Use in training: Use matrix-free AMG for iterative solves such as the pressure Poisson equation to save GPU memory and bandwidth.
- Pitfalls: Aggregated cells must be permuted into contiguous blocks (counting sort) so the restriction uses contiguous memory

```
# Full-hierarchy matrix-free V-cycle: P_l/R_l never materialized (per-aggregate reduce/broadcast with
# 1/sqrt(w)); only coarse operators A_l stay materialized (Galerkin RAP, permuted, Int32 indices).
_amg_index_type(n::Integer) = n <= typemax(Int32) ? Int32 : Int64
```

