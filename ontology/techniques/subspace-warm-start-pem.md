# Use subspace identification (N4SID) solution as the PEM nonlinear optimization initial guess (`subspace-warm-start-pem`)

- Category: `warm-start-continuation`
- Bottleneck: `ill-conditioning`, `iteration-count`
- Repositories: 1

Also known as: Use the subspace identification (N4SID) solution as the PEM nonlinear optimization initial guess

## Cases

### [JuliaControl/ControlSystemIdentification.jl](../../analyses/JuliaControl__ControlSystemIdentification.jl.md)

- Evidence: [src/pem.jl · newpem](https://github.com/JuliaControl/ControlSystemIdentification.jl/blob/6599aeb667e95cea335dbc2067ed54c1fd220b83/src/pem.jl), [src/subspace.jl · n4sid](https://github.com/JuliaControl/ControlSystemIdentification.jl/blob/6599aeb667e95cea335dbc2067ed54c1fd220b83/src/subspace.jl)
- Use in training: Start learned dynamics model (system ID) parameter optimization from a linear least-squares/subspace solution to reduce local minima and iterations.
- Pitfalls: with output nonlinearities the subspace init can't be used and falls back to small random init

```
sys0 = output_nonlinearity === nothing ? subspaceid(d, nx; zeroD, focus, stable) :
       0.001*ssrand(d.ny, d.nu, nx, proper=zeroD, Ts=d.Ts),
```

