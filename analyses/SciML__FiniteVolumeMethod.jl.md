# SciML/FiniteVolumeMethod.jl

## Overview
Vertex-centered FVM on a DelaunayTriangulation mesh → ODE (method of lines) → DifferentialEquations.jl. relevance: partial (CPU parallelism and sparse-Jacobian techniques for PDE-based environments).

## Speed claims
None. AirspeedVelocity benchmark for every PR (`.github/workflows/benchmark.yml`).

## Techniques
1. **Per-thread replicated du accumulation** (`src/equations/main_equations.jl::parallel_fvm_eqs!`, `src/solve.jl::get_multithreading_parameters`): triangles and boundary edges are chunked by thread count, each thread accumulates into its own column, then they are summed. DiffCache handles Dual numbers.
2. **Mesh-based Jacobian sparsity pattern** (`jacobian_sparsity`): sizehint with an average of 6 neighbors, N×N blocks for coupled systems.
3. **Linear template** (`specific_problems/diffusion_equation.jl`): du/dt=Au+b is assembled in advance, and 1 is appended to u to absorb b → `MatrixOperator`.
4. **Fix serial/parallel with Val**, 5. **geometry precomputation** (`TriangleProperties` NTuple{9}).

## Anti-patterns
- The linear template is assembled as a `zeros(n+1,n+1)` dense array and then `sparse` → O(n²) memory. For large meshes it should be assembled directly in COO.

## Sources
- https://github.com/SciML/FiniteVolumeMethod.jl/blob/c763fd3f7d1ada547265ed1484e128c2537cd6de/src/equations/main_equations.jl
- https://github.com/SciML/FiniteVolumeMethod.jl/blob/c763fd3f7d1ada547265ed1484e128c2537cd6de/src/solve.jl
- https://github.com/SciML/FiniteVolumeMethod.jl/blob/c763fd3f7d1ada547265ed1484e128c2537cd6de/src/specific_problems/diffusion_equation.jl
- https://github.com/SciML/FiniteVolumeMethod.jl/blob/c763fd3f7d1ada547265ed1484e128c2537cd6de/.github/workflows/benchmark.yml
