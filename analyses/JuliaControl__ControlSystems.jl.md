# JuliaControl/ControlSystems.jl analysis

- Commit ed87b31bf2e7cccdf66f6ba2054e574ccc0405a8 / 587 stars / relevance: partial

## Overview
LTI system analysis, design and simulation toolbox. There are no big performance claims, but its use of linear-algebra structure is textbook.

## Techniques
1. **Hessenberg shifted solve** (`freqresp.jl`): A=QHQᵀ once, then for each frequency the upper-Hessenberg (H-wI) is solved in O(n²) with Givens rotations (`ldiv2!`, reusing the rotation storage buffer `cs`). C is converted to complex in advance, so `mul!` has 0 allocations.
2. **Batched input term GEMM** (`timeresp.jl` `ltitr!`): compute all of `B*u[:,k]` at once, leaving only the A·x recursion in the loop.
3. **Workspace reuse**: `LsimWorkspace`, `BodemagWorkspace`, one per thread.
4. **Precompilation**: `precompilation.jl`.

## Use in training
In surrogate-model and MPC rollouts based on linear(ized) models: batched multiplication of input terms + state recursion, and a single factorization for repeated solves with the same matrix. For repeated calls, preallocate the workspace.

## Sources
- https://github.com/JuliaControl/ControlSystems.jl/blob/ed87b31bf2e7cccdf66f6ba2054e574ccc0405a8/lib/ControlSystemsBase/src/freqresp.jl
- https://github.com/JuliaControl/ControlSystems.jl/blob/ed87b31bf2e7cccdf66f6ba2054e574ccc0405a8/lib/ControlSystemsBase/src/timeresp.jl
- https://github.com/JuliaControl/ControlSystems.jl/blob/ed87b31bf2e7cccdf66f6ba2054e574ccc0405a8/lib/ControlSystemsBase/src/precompilation.jl
