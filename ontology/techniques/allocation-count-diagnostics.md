# Wrap the assembly loop in @allocations to measure and warn on allocation count each run (excluding sparsity-pattern growth and parallel fixed cost) (`allocation-count-diagnostics`)

- Category: `diagnose`
- Bottleneck: `memory-roundtrip`, `python-overhead`
- Repositories: 1

Also known as: Wrap the assembly loop in @allocations to measure and warn on allocation count every time (excluding sparse-pattern growth and parallel fixed cost)

## Cases

### [WIAS-PDELib/VoronoiFVM.jl](../../analyses/WIAS-PDELib__VoronoiFVM.jl.md)

- Evidence: [src/vfvm_assembly.jl · ncalloc::Int = @allocations for item in nodebatch(...); noallocs(matrix)](https://github.com/WIAS-PDELib/VoronoiFVM.jl/blob/0e89c506fe5e16a9313599b26735a85ffc9e140e/src/vfvm_assembly.jl)
- Use in training: In JIT-language (Julia, JAX, Numba) environment steps, make zero allocations per step a contract and measure it automatically.
- Pitfalls: If a type-unstable user physics function causes allocations, assembly slows down a lot -> this diagnostic catches it.

```
# Ignore allocation measurements while the sparse pattern is still
# growing: those allocations are initialization work
if allncallocs < num_cells(system.grid) / 2
    allncallocs = 0   # a few allocations not proportional to grid size are parallel fixed cost
```

