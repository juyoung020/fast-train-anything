# Small states and Jacobians as stack-allocated StaticArrays (SVector/SMatrix) (`static-small-matrices`)

- Category: `memory-layout`
- Bottleneck: `memory-bandwidth`, `memory-capacity`, `memory-roundtrip`, `python-overhead`
- Repositories: 3

Also known as: Small linear algebra with StaticArrays fixed-size vectors/matrices / Stack-allocate 3x3 rotations and 3-vectors with StaticArrays (SMatrix/SVector) / Stack-allocate small states and Jacobians with StaticArrays (SVector/SMatrix)

## Cases

### [JuliaDynamics/DynamicalSystems.jl](../../analyses/JuliaDynamics__DynamicalSystems.jl.md)

- Evidence: [test/benchmarks/qr_vs_staticqr.jl · lyapunovspectrum_static](https://github.com/JuliaDynamics/DynamicalSystems.jl/blob/f5d5ad3ad6a6dc16a9a9ec3a7072071b3670b381/test/benchmarks/qr_vs_staticqr.jl), [test/benchmarks/Mutable_vs_Immutable.jl · eom_towel](https://github.com/JuliaDynamics/DynamicalSystems.jl/blob/f5d5ad3ad6a6dc16a9a9ec3a7072071b3670b381/test/benchmarks/Mutable_vs_Immutable.jl)
- Effect: claim: static QR 3x faster with zero allocations; source: test/benchmarks/qr_vs_staticqr.jl; conditions: 3D towel map, 1e5 steps
- Use in training: Keep low-dimensional vehicle/joint states as fixed-size value types to remove per-step heap allocation (same idea as register residency in GPU kernels).
- Pitfalls: at larger dimensions (roughly tens or more) compile time and code size explode

```
@inline function eom_towel(x)
  SVector( 3.8*x1*(1-x1) - 0.05*(x2+0.35)*(1-2*x3), ...)
end
...
K = jac(u)*Q
Q, R = qr(K)
```

### [byuflowlab/SixDOF.jl](../../analyses/byuflowlab__SixDOF.jl.md)

- Evidence: [src/frames.jl · Rodrigues](https://github.com/byuflowlab/SixDOF.jl/blob/5f66d3bd7564add9e7cfb4516864e724d442f3df/src/frames.jl), [src/frames.jl · ReferenceFrame](https://github.com/byuflowlab/SixDOF.jl/blob/5f66d3bd7564add9e7cfb4516864e724d442f3df/src/frames.jl)
- Use in training: For small fixed-size linear algebra, use fixed-size value types (register-resident) instead of heap arrays.

```
return SMatrix{3,3,TF,9}(...)
_identity(::Type{TF}) where TF = SMatrix{3,3,TF,9}(1, 0, 0, 0, 1, 0, 0, 0, 1)
```

### [e271828e/Flight.jl](../../analyses/e271828e__Flight.jl.md)

- Evidence: [lib/FlightPhysics/src/control.jl · PIVector / Modeling.f_ode!](https://github.com/e271828e/Flight.jl/blob/67109d6fa146a0fd306b470c5809ea8a102d8504/lib/FlightPhysics/src/control.jl)
- Use in training: Keep 3x3 rotations, quaternions and small controller math in fixed-size types in registers and let the compiler unroll loops

```
input, sat_ext, k_p, k_i, k_l, β_p, bound_lo, bound_hi = map(SVector, (...))
x_i = SVector{N, Float64}(x)
sat_hi = out_free .>= bound_hi
```

