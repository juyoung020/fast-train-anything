# PEM on Kalman prediction error (innovation) + instability penalty + ML reweighting (`pem-kalman-residual-sysid`)

- Category: `gradient-based`
- Bottleneck: `iteration-count`, `numerical-drift`, `sample-efficiency`
- Repositories: 2

Also known as: Prediction-error method (PEM) using the Kalman filter innovation as the residual

## Cases

### [JuliaControl/ControlSystemIdentification.jl](../../analyses/JuliaControl__ControlSystemIdentification.jl.md)

- Evidence: [src/pem.jl · newpem (predloss, ml_reweight)](https://github.com/JuliaControl/ControlSystemIdentification.jl/blob/6599aeb667e95cea335dbc2067ed54c1fd220b83/src/pem.jl)
- Use in training: When fitting dynamics to real flight data, stabilize convergence by using the observer-corrected 1-step prediction error as loss instead of the whole rollout.
- Pitfalls: using 1-step prediction error instead of simulation error (focus=:simulation) avoids long-rollout gradient explosion. Larger h costs more (docstring)
- Pitfalls: multi-output repeats covariance-whitened refits with weighting=:ml

```
unstab = maximum(abs, eigvals(ForwardDiff.value.(syso.A - syso.K*syso.C))) >= 1
c1 + min(10*ForwardDiff.value(c1)*unstab, 1e6) + regularizer(p, syso)
```

### [PineTreeLabs/archimedes](../../analyses/PineTreeLabs__archimedes.md)

- Evidence: [src/archimedes/sysid/_pem.py · forward](https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/sysid/_pem.py), [src/archimedes/sysid/_pem.py · pem](https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/sysid/_pem.py)
- Use in training: When fitting simulator parameters to measured logs, using the filter innovation as the residual instead of pure simulation error fits without divergence even on long trajectories
- Pitfalls: Default lm, alternatives BFGS/L-BFGS-B and IPOPT (limited-memory)

```
@compile(kind="MX")
def scan_fn(carry_flat, input): ...
carry, scan_output = scan(scan_fn, init_carry, xs=inputs)
x_hat, e = scan_output[:nx], scan_output[nx:]
```

