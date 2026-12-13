# SciML/FiniteVolumeMethod1D.jl

## Overview
1D reaction-diffusion FVM → ODEProblem. relevance: partial (small, but an example of JIT precompilation and sparse patterns).

## Techniques
1. **Preallocated tridiagonal pattern** (`src/equations.jl::jacobian_sparsity`, nnz=3(n-2)+4) → `jac_prototype`.
2. **PrecompileTools workload** (`src/precompilation.jl`): precompile representative constructors and problems to reduce first-call latency.
3. **in-place + @inbounds right-hand side** (`pde_odes!`).
4. The Dirichlet boundary is overwritten every step with a DiscreteCallback.

## Anti-patterns
- It is a node loop, so D is evaluated 3 times per node (once if face-based, estimated).
- `update_rhs!` uses `rhs(u[begin], t)`; it seems it should be `u[end]` (estimated).

## Verification
heat/porous_medium/robin/fisher tests, AirspeedVelocity PR benchmark.

## Sources
- https://github.com/SciML/FiniteVolumeMethod1D.jl/blob/a6e46229a6f9263e4bb2fe26836c2d5106d45ec3/src/equations.jl
- https://github.com/SciML/FiniteVolumeMethod1D.jl/blob/a6e46229a6f9263e4bb2fe26836c2d5106d45ec3/src/solve.jl
- https://github.com/SciML/FiniteVolumeMethod1D.jl/blob/a6e46229a6f9263e4bb2fe26836c2d5106d45ec3/src/precompilation.jl
