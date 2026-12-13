# For the linear recurrence x[k+1]=A x[k]+B u[k], compute all B·u in one GEMM first (`batched-input-gemm-recurrence`)

- Category: `linear-algebra`
- Bottleneck: `launch-overhead`, `memory-roundtrip`
- Repositories: 1

Also known as: In the linear recurrence x[k+1]=A x[k]+B u[k], compute all of B·u first with one GEMM

## Cases

### [JuliaControl/ControlSystems.jl](../../analyses/JuliaControl__ControlSystems.jl.md)

- Evidence: [lib/ControlSystemsBase/src/timeresp.jl · ltitr!](https://github.com/JuliaControl/ControlSystems.jl/blob/ed87b31bf2e7cccdf66f6ba2054e574ccc0405a8/lib/ControlSystemsBase/src/timeresp.jl)
- Use in training: For linear model rollouts with fixed open-loop inputs (surrogates, MPC prediction), do the input term as one matmul and only the state recurrence sequentially.
- Pitfalls: if input is a state-feedback function u(x,t) it can't be prebatched (separate path)

```
mul!(x[:, 2:end], B, u[:, 1:end-1]) # Do all multiplications B*u[:,k] to save view allocations
for k=1:n-1
    mul!(x[:, k+1], A, x[:,k], true, true)
end
```

