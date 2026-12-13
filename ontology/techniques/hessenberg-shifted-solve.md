# Reduce A to Hessenberg once; solve (A-wI)\B per frequency in O(n²) with Givens rotations (`hessenberg-shifted-solve`)

- Category: `linear-algebra`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Decompose A to Hessenberg once, solve (A-wI)\B per frequency in O(n²) with Givens

## Cases

### [JuliaControl/ControlSystems.jl](../../analyses/JuliaControl__ControlSystems.jl.md)

- Evidence: [lib/ControlSystemsBase/src/freqresp.jl · freqresp! (hessenberg) / ldiv2!](https://github.com/JuliaControl/ControlSystems.jl/blob/ed87b31bf2e7cccdf66f6ba2054e574ccc0405a8/lib/ControlSystemsBase/src/freqresp.jl)
- Use in training: When repeatedly solving the same matrix with many shifts/parameters (frequency sweeps, multi-dt discretization), decompose once and repeat only shifted solves.
- Pitfalls: matrix types without hessenberg support fall back to freqresp_nohess (exception type differs across Julia versions)
- Pitfalls: convert C to complex beforehand to remove mul! allocations

```
F = hessenberg(sys.A); Q = Matrix(F.Q)
A = F.H; C = complex.(sys.C*Q); B = Q\sys.B
@inbounds for i in eachindex(w_vec)
    copyto!(Bc,B)
    ldiv2!(u, cs, A, Bc, shift = w) # solve (A-wI)X = B
    mul!(Ri, C, Bc, -1, 1)
```

