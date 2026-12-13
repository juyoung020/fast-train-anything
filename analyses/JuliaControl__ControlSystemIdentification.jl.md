# JuliaControl/ControlSystemIdentification.jl

## Overview
ControlSystems.jl-compatible system identification toolbox. ARX (least squares, TLS), PLR, N4SID and PBSID subspace methods, PEM (prediction error method), LPV, frequency-response estimation. It connects to training speedup in the sense of "mathematics for fitting dynamics models from data quickly and stably". relevance: partial.

## Speed claims
None.

## Techniques
1. **Subspace warm start** (subspace-warm-start-pem, new): `newpem` default initial value `sys0 = subspaceid(...)`.
2. **Tridiagonal A parametrization** (tridiagonal-state-parametrization, new): `trivec(A)`; non-identifiable directions are removed when computing the covariance.
3. **Kalman prediction-error PEM** (pem-kalman-residual-sysid): instability penalty `min(10*c1*unstab,1e6)` in `predloss`, multi-output ML reweighting (`ml_reweight`).
4. **ForwardDiff gradients** (forward-mode-dual-ad, new): `autodiff=AutoForwardDiff()` default, `AutoFiniteDiff()` alternative.

## Verification
- `test/` per-feature tests: generate data from a known system and compare the identification result.

## Anti-patterns
- `subspace.jl` `proj(A,B) = (svd!(B*B') \ (A*B')')'`: the comment states "can be improved with QR". Normal equations square the condition number.

## Sources
- https://github.com/JuliaControl/ControlSystemIdentification.jl/blob/6599aeb667e95cea335dbc2067ed54c1fd220b83/src/pem.jl
- https://github.com/JuliaControl/ControlSystemIdentification.jl/blob/6599aeb667e95cea335dbc2067ed54c1fd220b83/src/subspace.jl
- https://github.com/JuliaControl/ControlSystemIdentification.jl/blob/6599aeb667e95cea335dbc2067ed54c1fd220b83/src/arx.jl
