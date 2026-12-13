# loco-3d/crocoddyl — contact robot optimal control FDDP (relevance: core)

## Overview
A C++ library with DDP-family solvers (FDDP, Box-FDDP, KKT, Ipopt interface). Dynamics derivatives use Pinocchio's analytic derivatives, multithreading is OpenMP, and derivative code generation is by CppADCodeGen. No speed numbers in the README.

## Techniques
1. **Per-node parallel derivatives** (`shooting.hxx::calc/calcDiff`): calcDiff is run separately at each node of the horizon with `parallelFor(0, T_, nthreads_, ...)`. Each node has a dedicated data object so there is no contention. The cost sum is obtained with `#pragma omp simd reduction`.
2. **Riccati backward pass** (`fddp.hxx::computeActionValueFunction/computePolicy`): Fxᵀ·Vxx is computed once and reused for both Qxx and Qxu. Then Quu is solved with Cholesky to get K and k. Each step has a `START_PROFILER` name attached.
3. **Feasibility-driven multiple shooting (FDDP)**: starts from an initial guess that still has dynamics gaps. The expected improvement `dPhiexp_ = dVexp_ + α·υ·dfeas_` reduces cost and gap together. Hybrid shooting sets the interval length with `T / max(3, nthreads)` to match the number of threads.
4. **Regularization schedule**: ÷5 if the step succeeds, ×10 if it fails. The same value is added to the diagonals of Vxx, Qxx and Quu.
5. **Code generation** (`codegen/action.hxx`): calc, calcDiff, the terminal node and quasiStatic are recorded as AD tapes. These are dumped as C source and built into a GCC or Clang dynamic library. Parameters are passed at run time, so there is no need to recompile.

## Verification and measurement
- `benchmark/*_timings.cpp`: runs 50,000 times per component and gives mean and standard deviation in µs. The solver benchmark takes the number of trials and the gait type as arguments.

## Use in training
- When producing RL demonstrations or warm-start data with trajectory optimization, an infeasible interpolated trajectory can be fed to FDDP as is.
- If moving to the GPU, spread it as a (nodes × environments) grid (estimated).
- If derivatives are the hotspot, replace them with AD-tape code generation.

## Sources
- https://github.com/loco-3d/crocoddyl/blob/4d12efc344344d2bcfc8a9ffdd67df4b1afea70d/include/crocoddyl/core/optctrl/shooting.hxx
- https://github.com/loco-3d/crocoddyl/blob/4d12efc344344d2bcfc8a9ffdd67df4b1afea70d/include/crocoddyl/core/solvers/fddp.hxx
- https://github.com/loco-3d/crocoddyl/blob/4d12efc344344d2bcfc8a9ffdd67df4b1afea70d/include/crocoddyl/core/codegen/action.hxx
- https://github.com/loco-3d/crocoddyl/blob/4d12efc344344d2bcfc8a9ffdd67df4b1afea70d/benchmark/arm_manipulation_timings.cpp
