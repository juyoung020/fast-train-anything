# SciML/OrdinaryDiffEq.jl analysis

## Overview
Julia ODE/DAE solver monorepo (about 60 subpackages under lib/). Commit `fff26e8`. Speed comes from "making the solver do less work" (algorithm selection, reuse, control).

## Speed claims
No quantitative numbers in the repository (SciMLBenchmarks is separate, estimated).

## Techniques
1. **Automatic stiffness switching** `lib/OrdinaryDiffEqDefault/src/default_alg.jl::is_stiff/default_autoswitch`. Stiffness is judged by `eigen_est*dt/stability region size`, and switching happens after a number of consecutive judgments. A solver table is chosen by size and tolerance (>500 KrylovFBDF, >50 FBDF, small systems Rodas5P/Rosenbrock23, nonstiff Tsit5/Vern7). A NaN estimate counts as stiff.
2. **Jacobian and W reuse** `OrdinaryDiffEqDifferentiation/src/derivative_utils.jl::do_newJW`. If the change rate of γdt is below the cutoff and Newton converges well, refactorization is skipped. Rosenbrock uses `jac_reuse_gamma_tol=0.03` and `max_jac_age`. For linear systems, Hessenberg re-shifting is O(n²).
3. **PI/PID controller** `OrdinaryDiffEqCore/src/integrators/controllers.jl`.
4. **SIMD stage pairing** `OrdinaryDiffEqSIMDRK/src/perform_step.jl`: two independent stages are bundled with `Vec` and the RHS is called with SIMD element types.
5. **FSAL**, **@muladd/@.. fused broadcast** (Tsit5).
6. **PR benchmark gate** `.github/workflows/benchmark.yml` (AirspeedVelocity, ubuntu-latest).

## Use in training
Adaptive simulation that uses implicit solves only in contact and high-stiffness intervals, with Jacobian reuse to cut implicit step cost and a controller to reduce rejected steps.

## Anti-patterns
- Shared-runner benchmarks are noisy. History of a NaN stiffness-estimate bug.

## Sources
- https://github.com/SciML/OrdinaryDiffEq.jl/blob/fff26e8ae9f8e659f7bd40fe3898d585eac84afb/lib/OrdinaryDiffEqDefault/src/default_alg.jl
- https://github.com/SciML/OrdinaryDiffEq.jl/blob/fff26e8ae9f8e659f7bd40fe3898d585eac84afb/lib/OrdinaryDiffEqDifferentiation/src/derivative_utils.jl
- https://github.com/SciML/OrdinaryDiffEq.jl/blob/fff26e8ae9f8e659f7bd40fe3898d585eac84afb/lib/OrdinaryDiffEqSIMDRK/src/perform_step.jl
- https://github.com/SciML/OrdinaryDiffEq.jl/blob/fff26e8ae9f8e659f7bd40fe3898d585eac84afb/lib/OrdinaryDiffEqCore/src/integrators/controllers.jl
- https://github.com/SciML/OrdinaryDiffEq.jl/blob/fff26e8ae9f8e659f7bd40fe3898d585eac84afb/.github/workflows/benchmark.yml
