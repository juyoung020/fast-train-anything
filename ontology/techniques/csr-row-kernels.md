# Convert sparse matrix CSC to CSR + row (cell) oriented kernels (`csr-row-kernels`)

- Category: `memory-layout`
- Bottleneck: `memory-bandwidth`, `uncoalesced-access`
- Repositories: 1

Also known as: Sparse-matrix CSC->CSR switch + row (cell)-based kernels

## Cases

### [mberto79/XCALibre.jl](../../analyses/mberto79__XCALibre.jl.md)

- Evidence: [docs/src/benchmarks.md · change of the sparse matrix storage format from CSC to CSR](https://github.com/mberto79/XCALibre.jl/blob/e22f1a32f6fcf8812041c7fd0b5d740a855e6c45/docs/src/benchmarks.md), [src/Multithread/spmvm.jl · CPU multithreaded SpMV](https://github.com/mberto79/XCALibre.jl/blob/e22f1a32f6fcf8812041c7fd0b5d740a855e6c45/src/Multithread/spmvm.jl)
- Effect: claim: The main cause of the GPU's ~17x (vs v0.3.2 single core); source: docs/src/benchmarks.md; conditions: RTX 2060, 500k cells
- Use in training: Choose row-oriented storage so one thread per cell/entity writes only its own row, eliminating atomics and scattered writes.

