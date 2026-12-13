# Reinterpret a 1D state vector as a static-size PtrArray without allocation (`zero-alloc-array-wrap`)

- Category: `memory-layout`
- Bottleneck: `memory-bandwidth`, `python-overhead`
- Repositories: 1

Also known as: Reinterpret the 1D state vector without allocation as a static-size PtrArray

## Cases

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- Evidence: [src/solvers/dg.jl · wrap_array](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dg.jl)
- Use in training: Make the flat vector seen by the integrator and optimizer and the multidimensional array seen by kernels the same memory with no copy
- Pitfalls: Segfaults without GC.@preserve, and incompatible with AD (Dual) so it falls back to a regular Array

```
PtrArray(pointer(u_ode),
         (StaticInt(nvariables(equations)),
          ntuple(_ -> StaticInt(nnodes(dg)), ndims(mesh))...,
          nelements(dg, cache)))
```

