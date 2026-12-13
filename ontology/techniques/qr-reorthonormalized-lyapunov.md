# Re-orthonormalize the tangent space by QR every step and accumulate log of R diagonal (Lyapunov spectrum) (`qr-reorthonormalized-lyapunov`)

- Category: `problem-structure`
- Bottleneck: `numerical-drift`
- Repositories: 1

Also known as: Reorthogonalize the tangent space with QR every step and accumulate log of R diagonal (Lyapunov spectrum)

## Cases

### [JuliaDynamics/DynamicalSystems.jl](../../analyses/JuliaDynamics__DynamicalSystems.jl.md)

- Evidence: [test/benchmarks/qr_vs_staticqr.jl · lyapunovspectrum_normal](https://github.com/JuliaDynamics/DynamicalSystems.jl/blob/f5d5ad3ad6a6dc16a9a9ec3a7072071b3670b381/test/benchmarks/qr_vs_staticqr.jl)
- Use in training: Diagnose chaoticity (risk of rollout gradient explosion) of learned dynamics/policy closed loops via Lyapunov exponents.

```
for i in 1:D
    λ[i] += log(abs(R[i, i]))
end
```

