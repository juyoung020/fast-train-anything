# N-body particle interactions in O(N) via FMM (p=4, ncrit=50, θ=0.4) (`fast-multipole-interaction`)

- Category: `algo-selection`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: N-body particle interactions in O(N) via FMM (p=4, ncrit=50, theta=0.4)

## Cases

### [byuflowlab/FLOWUnsteady](../../analyses/byuflowlab__FLOWUnsteady.md)

- Evidence: [src/FLOWUnsteady_simulation.jl · vpm_UJ = vpm.UJ_fmm / vpm_fmm = vpm.FMM(; p=4, ncrit=50, theta=0.4, …)](https://github.com/byuflowlab/FLOWUnsteady/blob/66d986673b5fce034d594127fa3b41c4dbd58e9b/src/FLOWUnsteady_simulation.jl)
- Use in training: Use multipole approximation instead of exhaustive O(N^2) for many-entity interactions (swarms, particle sensors)
- Pitfalls: Selectable direct sum (vpm.UJ_direct) — direct sum may be faster at small scale (estimate)
- Pitfalls: FMM implementation lives in a separate repo (FLOWVPM/ExaFMM)

