# mberto79/XCALibre.jl

## Overview
Julia unstructured FVM CFD, with CPU/GPU single source via KernelAbstractions. A core repository with lots of material for speeding up GPU simulation.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| GPU about 17x | docs/src/benchmarks.md | RTX 2060, 500k-cell 3D BFS, versus v0.3.2 single core |
| v0.3.3 CPU 2–5x | docs/src/benchmarks.md | Same baseline |

## Techniques
1. **Mixed-precision iterative refinement**: `src/Solve/Solve_1_mixed_precision.jl`: MixedF32 (achieves 1e-5), MixedF16 (off-diagonal F16, unit-diagonal scaling, achieves 1e-3). Residual and update in FP64.
2. **CSR + row-based kernel**: the main reason for the 17x (documentation).
3. **Fused term generation**: `Discretise_2_generated_distretisation.jl` one kernel per cell, a lightweight copy of kernel arguments.
4. **Matrix-free AMG transfer**: `Solve/AMG/7_AMG_matrix_free_hierarchy.jl`, Int32 indices automatically.
5. **Mesh reordering**: `Mesh/Mesh_2_reorder.jl` RCM/Morton, skipped if the improvement is under 10 %.
6. **NUMA first-touch** — `Multithread/firsttouch.jl`.
7. **Lagged-term extrapolation**: `Solve/Solve_2_lagged_terms.jl`.

## Verification and measurement
- Time-order verification examples, AMG verification, benchmarks against OpenFOAM (settings disclosed).

## Anti-patterns
- Multiples are against an old single-core version.

## Sources
- https://github.com/mberto79/XCALibre.jl/blob/e22f1a32f6fcf8812041c7fd0b5d740a855e6c45/docs/src/benchmarks.md
- https://github.com/mberto79/XCALibre.jl/blob/e22f1a32f6fcf8812041c7fd0b5d740a855e6c45/src/Solve/Solve_1_mixed_precision.jl
- https://github.com/mberto79/XCALibre.jl/blob/e22f1a32f6fcf8812041c7fd0b5d740a855e6c45/src/Discretise/Discretise_2_generated_distretisation.jl
- https://github.com/mberto79/XCALibre.jl/blob/e22f1a32f6fcf8812041c7fd0b5d740a855e6c45/src/Solve/AMG/7_AMG_matrix_free_hierarchy.jl
- https://github.com/mberto79/XCALibre.jl/blob/e22f1a32f6fcf8812041c7fd0b5d740a855e6c45/src/Mesh/Mesh_2_reorder.jl
