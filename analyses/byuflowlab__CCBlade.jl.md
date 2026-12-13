# byuflowlab/CCBlade.jl

commit `2a3838d10703d805d5b864de95165a57a09b6bbb` · Julia · relevance: core

## Overview
BEM analysis of propellers and wind turbines. The core is a one-variable formulation with guaranteed convergence (Ning 2014) and a differentiation-friendly design.

## Speed claims
None (README: "provably convergent", "Compatible with AD tools like ForwardDiff").

## Techniques
1. **One-variable residual + bracketed Brent (scalar-residual-bracketed-root, new technique)**: `src/CCBlade.jl` `solve`: residual in the inflow angle φ, search for a `firstbracket(npts=10)` sign change in quadrant order (q1~q4) → `FLOWMath.brent`. If bracketing fails, warning + zero load.
2. **ImplicitAD (implicit-function-ad, new technique)**: `phistar = implicit(solve, residual, xv, pv)`: AD does not trace the Brent iterations but takes derivatives at the converged solution through the implicit function theorem.
3. **Search-direction heuristic (search-direction-heuristic, new technique)**: the signs of Vx and Vy decide the quadrant order and reverse search.
4. Section arrays are called with broadcasting (`solve.(Ref(rotor), sections, ops)`), and `Base.similar` is defined in a struct to produce the broadcast result array.

## Use in training
Make the propeller model of a drone environment a convergence-guaranteed root finder (an iteration cap and fewer branches when batched), and differentiate iterative solves through the implicit function theorem in differentiable simulation.

## Sources
- https://github.com/byuflowlab/CCBlade.jl/blob/2a3838d10703d805d5b864de95165a57a09b6bbb/src/CCBlade.jl
- https://github.com/byuflowlab/CCBlade.jl/blob/2a3838d10703d805d5b864de95165a57a09b6bbb/README.md
