# WIAS-PDELib/VoronoiFVM.jl — Voronoi finite-volume multiphysics PDE (relevance: core)

## Overview
The user writes only the local physics functions of nodes (storage, reaction, source) and edges (flux). The package does the rest: it gets the local Jacobian with ForwardDiff, assembles it into a sparse matrix (ExtendableSparse), and solves with Newton, adaptive time steps and parameter embedding. No speed numbers.

## Techniques
1. **Colored-partition parallel assembly** (`vfvm_assembly.jl`): only same-color partitions are assembled concurrently with `Threads.@threads`, so no atomics are needed. Edges update the DOFs at both ends together, so the node-loop coloring invariant cannot be used and they are handled separately.
2. **Allocation-count diagnostics**: the whole assembly loop is wrapped with `@allocations` and measured. It is ignored if the sparsity pattern is still growing or if the allocation count is less than half the number of cells (parallel fixed cost). A device that catches type instability in the user's physics functions.
3. **Local AD + sparse assembly**: `ResJacEvaluator` obtains the residual and Jacobian at once with local Duals. A global generic operator is handled by adding sparsity detection and greedy coloring to `AutoSparse(AutoForwardDiff())`.
4. **Reuse of factorization and preconditioner**: with `factorize_every_newtonstep=false`, Newton iterations within a time step reuse the existing factorization, and with `factorize_every_timestep=i` a new factorization is made every i steps. Uses `reinit!(...; reuse_precs)` of `LinearSolve`.
5. **Adaptive steps and continuation**: Δt is multiplied by 1.2 on success and by 0.5 on failure. The criterion is the update size (Δu_opt). The damping grows by ×1.2 from d0=1. On failure the exception is caught, the step is reduced and retried.
6. **Termination conditions**: finishes with abstol, reltol (relative to the first update) and rounding stagnation (tol_round for max_round consecutive times).
7. **History instrumentation**: records linear-system setup time, solve time, factorization count and linear iteration count.

## Use in training
- Environment kernels with scatter assembly remove atomics by coloring.
- In JIT-language environments, make zero allocation per step an automatically measured contract.
- Implicit integration reuses factorizations across several steps.
- Hard solutions are approached with parameter embedding (a continuation like a curriculum).

## Sources
- https://github.com/WIAS-PDELib/VoronoiFVM.jl/blob/0e89c506fe5e16a9313599b26735a85ffc9e140e/src/vfvm_assembly.jl
- https://github.com/WIAS-PDELib/VoronoiFVM.jl/blob/0e89c506fe5e16a9313599b26735a85ffc9e140e/src/vfvm_solvercontrol.jl
- https://github.com/WIAS-PDELib/VoronoiFVM.jl/blob/0e89c506fe5e16a9313599b26735a85ffc9e140e/src/vfvm_linsolve.jl
- https://github.com/WIAS-PDELib/VoronoiFVM.jl/blob/0e89c506fe5e16a9313599b26735a85ffc9e140e/src/vfvm_system.jl
