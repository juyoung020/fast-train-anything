# JuliaDynamics/DynamicalSystems.jl

## Overview
A meta-package that re-exports subpackages such as ChaosTools and Attractors, plus interactive visualization. This repository's code contains no algorithm body; microbenchmarks related to static arrays remain in `test/benchmarks/`. relevance: partial.

## Speed claims
| Claim | Source | Condition |
|---|---|---|
| "qr static is 3 times faster and does 0 allocations." | test/benchmarks/qr_vs_staticqr.jl | 3-dimensional towel map, 1e5 steps, a comment with no measurement log |

## Techniques
1. **StaticArrays small matrices** (static-small-matrices): 0 allocations with SVector state and @SMatrix Jacobians; benchmark comparing recreation of an immutable struct vs mutable fields.
2. **QR reorthonormalized Lyapunov** (qr-reorthonormalized-lyapunov, new): mathematics for diagnostics.

## Sources
- https://github.com/JuliaDynamics/DynamicalSystems.jl/blob/f5d5ad3ad6a6dc16a9a9ec3a7072071b3670b381/test/benchmarks/qr_vs_staticqr.jl
- https://github.com/JuliaDynamics/DynamicalSystems.jl/blob/f5d5ad3ad6a6dc16a9a9ec3a7072071b3670b381/test/benchmarks/Mutable_vs_Immutable.jl
