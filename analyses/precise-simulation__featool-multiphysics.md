# precise-simulation/featool-multiphysics analysis

## Overview
A MATLAB FEM multiphysics toolbox. The repository's `.m` files have **only help headers** and no implementation body (e.g., `core/assemblea.m` is entirely comments over 54 lines). So techniques are confirmed only through documented options. commit 1fca801.

## Speed claims
None.

## Techniques (documentation evidence)
1. **Chunked assembly**: `core/assemblea.m`: assemble `n_cmax {50000}` cells at a time to limit memory. In training, an upper bound on the vectorized batch.
2. **COO triplets → sparse once**: described in the same file.
3. **Picard → Newton switch + relaxation schedule**: `solvestat.m`: if `nsolve<0`, |nsolve| Picard iterations then Newton, and `nlrlx` has an expression like `0.5*(1+(it>5))`.
4. **Dual termination criteria**: `toldef`, `tolchg` (relative/absolute selectable).
5. Linear solvers: mumps by default, gmres/bicgstab/amg. For time integration `solvetime.m` has a second-order fractional-step-θ.

## Anti-patterns
- The Newton Jacobian defaults to numerical differentiation (jac=0).

## Sources
- https://github.com/precise-simulation/featool-multiphysics/blob/1fca801ad3c54cf7e2c90b0bf3c2e21255e4bcef/core/assemblea.m
- https://github.com/precise-simulation/featool-multiphysics/blob/1fca801ad3c54cf7e2c90b0bf3c2e21255e4bcef/solvestat.m
