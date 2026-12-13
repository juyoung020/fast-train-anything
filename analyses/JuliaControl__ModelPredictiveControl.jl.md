# JuliaControl/ModelPredictiveControl.jl

## Overview
A Julia package for MPC and moving-horizon estimation (MHE) of linear, nonlinear and DAE models. Solves QPs (OSQP, DAQP) and NLPs (Ipopt, MadNLP) with JuMP; transcription by single and multiple shooting, trapezoidal and orthogonal collocation. It collects techniques for quickly re-solving a problem of the same structure every cycle. relevance: core.

## Speed claims
None (benchmarks are for CI comparison).

## Techniques
### 1. Shift warm start (shifted-warm-start-mpc)
`src/controller/transcription.jl` `set_warmstart!`: ΔU is shifted by nu with 0 at the end; the state, algebraic and collocation blocks are also shifted by one slot, with the last one duplicated. On failure, the warm start is cleared.

### 2. Value and gradient memoization (objective-memo-cache)
`nonlinmpc.jl` `update_objective!`/`update_con!`: `value_and_gradient!`/`value_and_jacobian!` only when `isdifferent(Z̃_arg, Z̃_J)`. JuMP's separate callbacks (value, gradient) share the rollout.

### 3. Sparse AD (jacobian-coloring) + prepare cache (ad-preparation-reuse)
`AutoSparse(AutoForwardDiff; TracerSparsityDetector, GreedyColoringAlgorithm)`, `prepare_gradient/jacobian/hessian` + `Cache(...)` work buffer.

### 4. Allocation-free RK4 supersampling (fixed-step-integration)
`src/model/solver.jl`: view of the preallocated k̄ buffer, first-order hold of the input (`isdifferent(u, unext)`).

### 5. Other
- `precompile.jl` workload precompilation (precompile-workload)
- `limit_solve_time(optim, Ts)` solver time limit (limit-solve-time)

## Verification and measurement
- Feature tests + Aqua + doctest. Benchmarks are `benchmark/` SUITE, and `.github/workflows/benchmark.yml` posts an AirspeedVelocity comparison comment on PRs labeled `benchmark`.

## Anti-patterns
- Nothing notable. However, benchmarks on shared runners are for reference, not for blocking.

## Sources
- https://github.com/JuliaControl/ModelPredictiveControl.jl/blob/6542fb7638d9ff793c30af873b38ed64c6716592/src/controller/transcription.jl
- https://github.com/JuliaControl/ModelPredictiveControl.jl/blob/6542fb7638d9ff793c30af873b38ed64c6716592/src/controller/nonlinmpc.jl
- https://github.com/JuliaControl/ModelPredictiveControl.jl/blob/6542fb7638d9ff793c30af873b38ed64c6716592/src/general.jl
- https://github.com/JuliaControl/ModelPredictiveControl.jl/blob/6542fb7638d9ff793c30af873b38ed64c6716592/src/model/solver.jl
- https://github.com/JuliaControl/ModelPredictiveControl.jl/blob/6542fb7638d9ff793c30af873b38ed64c6716592/.github/workflows/benchmark.yml
