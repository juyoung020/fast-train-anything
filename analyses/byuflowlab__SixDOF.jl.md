# byuflowlab/SixDOF.jl analysis

## Overview
The right-hand side `sixdof!(ds, s, params, time)` of BYU FLOW Lab's 6DOF aircraft equations of motion (in-place, compatible with DifferentialEquations.jl). Aerodynamics (StabilityDeriv), propulsion (MotorPropBatteryDataFit), gravity, atmosphere and controller plug in as abstract types. relevance: partial.

## Speed claims
None.

## Techniques
- **Type-generic right-hand side (type-generic-ad-friendly-rhs)**: all structs such as `State{TF}` have a TF parameter → ForwardDiff/ReverseDiff Jacobians over all 71 inputs in `test/testderiv.jl`.
- **StaticArrays (static-small-matrices)**: `frames.jl` `Rodrigues`, `ReferenceFrame` are SMatrix{3,3}/SVector{3}.

## Anti-patterns
- Heap allocation and general solves in `sixdof!` `Vb = [u, v, w]`, `I = [...]`, `I \ (...)` (TODO comment). Inertia is constant, so the inverse could be precomputed (estimated).
- Euler-angle singularity.

## Sources
- https://github.com/byuflowlab/SixDOF.jl/blob/5f66d3bd7564add9e7cfb4516864e724d442f3df/src/SixDOF.jl
- https://github.com/byuflowlab/SixDOF.jl/blob/5f66d3bd7564add9e7cfb4516864e724d442f3df/src/frames.jl
- https://github.com/byuflowlab/SixDOF.jl/blob/5f66d3bd7564add9e7cfb4516864e724d442f3df/test/testderiv.jl
