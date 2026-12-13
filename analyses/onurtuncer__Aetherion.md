# onurtuncer/Aetherion analysis

## Overview
A C++23 6DOF aircraft and rocket flight-dynamics library combining Featherstone 6D spatial-vector algebra (SVA), SE(3)×R^n Lie-group RKMK integrators (explicit RK4, a 3-stage 5th-order implicit Radau IIA), an invariant EKF (SE₂(3)), and CppAD automatic differentiation. While focusing on numerical accuracy and NASA validation (TM-2015-218675 Scenario 17), it implements many practical performance techniques in implicit-stage Newton solves and AD tape caching. relevance: core.

## Speed claims
No quantitative throughput benchmark numbers in the README (only a trajectory-accuracy comparison with NASA TM-2015-218675 is included).

## Techniques
- **Dynamic-parameter AD tape reuse (`parametric-ad-tape-reuse`)**: `TapeParameter<S>` of `TapeParameters.h` and `forward_or_retape` of `Newton.h` register the start state, time, step size and control inputs as CppAD dynamic parameters (`new_dynamic`), so the tape is not re-recorded every step. To avoid the pitfall that a stale tape yields NaN when the branch direction changes, a zeroth-order evaluation is done first with `check_for_nan(false)` and re-recording happens only when `compare_change_number() > 0`.
- **Single-sweep vector forward Jacobian (`single-sweep-vector-forward-jacobian`)**: when `tape_jacobian` of `Newton.h` is `opt.jacobian_single_sweep=true`, n directions are propagated simultaneously in one tape traversal with `tape.Forward(1, n, I)` to get a dense Jacobian.
- **Newton loop with separate residual/Jacobian (`split-residual-jacobian-newton`)**: with the `SplitResidualJacobian` concept, only the residual is evaluated at line-search trial points, and with `report_step_norm=false`, the Jacobian and linear solve are skipped as soon as the residual converges.
- **Fixed-size Eigen Newton (`compile-time-fixed-eigen-newton`)**: `NewtonSolve<N>` uses stack-resident `Eigen::Matrix<double, N, N>` with compile-time dimensions, removing heap allocation inside the Newton loop.
- **Two-stage decomposed trim solver (`decoupled-two-stage-trim`)**: `TrimSolver.h` decomposes the problem into a longitudinal `(alpha, de)` 2×2 CppAD Newton and a thrust 1D bisection, reducing the coupled dimension.
- **Branch-free AD-friendly environment models (`branch-free-ad-environment`)**: scalar templates and branch-free formulas reduce AD-tape invalidation in the atmosphere and gravity models.

## Verification and measurement method
NASA TM-2015-218675 Atmospheric Scenario 17 two-stage rocket trajectory comparison (within 0.2% in first-stage burn and coast segments), a bit-identity test of `test_NewtonEvaluations.cpp`'s single sweep vs the default driver, and CI with ASan/UBSan, Clang-Tidy and mutation testing.

## Anti-patterns
- `RadauIIA_RKMK_ProductSE3::step` has a compile-time constant `NewtonDim` yet uses the `Eigen::VectorXd` dynamic path and recomputes `colPivHouseholderQr().solve(-r)` at every Newton iteration (costly compared with modified-Newton Jacobian reuse or a fixed-size LU, estimated).
- The `NewtonOptions` defaults are `report_step_norm=true` and `jacobian_single_sweep=false`, so safety and diagnostics come first; to get the best performance the options must be switched explicitly.

## Sources
- https://github.com/onurtuncer/Aetherion/blob/50611b6fa2c8e54343a89fd62c512cf1867628ee/README.md
- https://github.com/onurtuncer/Aetherion/blob/50611b6fa2c8e54343a89fd62c512cf1867628ee/Aetherion/ODE/RKMK/Core/Newton.h
- https://github.com/onurtuncer/Aetherion/blob/50611b6fa2c8e54343a89fd62c512cf1867628ee/Aetherion/ODE/RKMK/Core/NewtonOptions.h
- https://github.com/onurtuncer/Aetherion/blob/50611b6fa2c8e54343a89fd62c512cf1867628ee/Aetherion/ODE/RKMK/Core/TapeParameters.h
- https://github.com/onurtuncer/Aetherion/blob/50611b6fa2c8e54343a89fd62c512cf1867628ee/Aetherion/ODE/RKMK/Integrators/RadauIIA_RKMK_ProductSE3.h
- https://github.com/onurtuncer/Aetherion/blob/50611b6fa2c8e54343a89fd62c512cf1867628ee/Aetherion/FlightDynamics/Trim/TrimSolver.h
