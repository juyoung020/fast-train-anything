# e271828e/Redstone.jl analysis

## Overview
A Julia hybrid simulation framework that describes continuous dynamics, multirate discrete dynamics and events (root-finding) as a hierarchical block graph, flattens and statically compiles it at build time, and runs steps with zero allocations. It mainly targets aircraft GNC, but the structure is general-purpose, and it is rich in performance-engineering examples that push the Julia compiler's inference, escape analysis and GC barrier characteristics to the limit. relevance: core.

## Speed claims
| Benchmark (Apple M4, Julia 1.13.4, FP64) | PathSim 0.33 | Redstone.jl | Multiple | Source |
|---|---:|---:|---:|---|
| 100 feedback loops (300 components, RK4, 1 ms, logging off) | 2300 µs/step | 1.6 µs/step | 1400x | `design/reports/20261210_pathsim_comparison/report.md` |
| 10 feedback loops (RK4, 1 ms) | 250 µs/step | 0.32 µs/step | 780x | Same |
| 1 feedback loop (RK4, 1 ms) | 36 µs/step | 0.21 µs/step | 170x | Same |
| Heat equation n=400 (RK4) | 30 µs/step | 1.3 µs/step | 23x | Same |
| Stiff Robertson 10,000 s (explicit BS3 vs implicit) | 0.07 s | 5.5 s | 1/80x | Same |

## Techniques
- **Per-type flat cell storage (`per-eltype-cell-store`)**: `StoreBundle`/`CellStore{T}` of `src/store.jl` flatten heterogeneous port types into contiguous `Vector{T}` per leaf element type. `CellAddr{P,K}` keeps only the port types as type parameters and stores buffer offsets (`NTuple{K,Int}`) as fields, so many instances of the same component share a single compiled body.
- **Chunked tuple walks + `@noinline` barrier (`chunked-unrolled-tuple-walk`)**: `mutable struct Chunk` of `src/executor.jl` and `_unrolled` of `src/store.jl` bundle the schedule into static tuples per chunk and expand them in bulk with `@generated`. This works around the `Base.tail` recursion breaking type inference at 32 or more elements, and by making `Chunk` a `mutable`, only one pointer is passed at the `@noinline` boundary instead of a value copy.
- **Dual ZOH walk (`two-arity-zoh-walk`)**: in `src/executor.jl`, the continuous internal stages (0-argument) run a walk with the discrete entries removed so gate branches are zero, and the `(tick - Φ) % D == 0` check on `Gated{E}` entries runs only at boundaries (tick argument).
- **Escape analysis `@noinline` barrier (`escape-analysis-noinline-barrier`)**: with `gather_input_barrier` of `src/store.jl`, gathering inputs for field-store-only consumers is hidden behind a function boundary, blocking the $O(N^3)$ compile-time explosion in Julia 1.13 escape analysis (40 seconds at 200 wide) for about 3 ns of runtime cost (0 allocations).
- **Value-type execution cursor (`enum-execution-cursor`)**: `ExecutionCursor` of `src/executor.jl` stores the function name as `@enum CursorFn::Int` instead of `Symbol`, eliminating the ordered atomic store barrier for GC references and letting LLVM merge and remove adjacent stores.
- **Schema validation at code-generation time (`compile-time-conformance-check`)**: `scatter_group!`, `_store_successor!` and `_merge_modes!` decide field-set and type agreement at the `@generated` stage, so no runtime check cost remains on the normal path.
- **Precompile workload (`precompile-workload`)**: `src/precompile.jl` bakes the RK4/BS3/trim/linearization/checkpoint paths into the package image with `PrecompileTools`, holding the first-run time to 1.5 seconds.
- **Type-generic AD linearization (`type-generic-ad-friendly-rhs`)**: `src/stepper.jl` and `src/linearize.jl` freeze the discrete cells and seed only the continuous buffer with `ForwardDiff.Dual` to get the exact Jacobian.
- **Zero-allocation regression test (`allocation-budget-test`)**: `test/test_executor.jl` asserts `allocated_bytes(...) == 0` in CI for walks of up to 120 chunks and 40 events.

## Verification and measurement method
About 12,300 assertions and 99.4% line coverage (self-audit report), bit-identical replay from input traces (`test/test_trace.jl`), a 0-byte allocation canary (`test/test_executor.jl`), and a cross-benchmark with PathSim showing the same error (about 2e-12).

## Anti-patterns
- Because of the leaf-expansion approach, compile time rises sharply when a single state array exceeds 512 elements, making it unsuitable for large PDE/grid models.
- It supports only explicit integrators, so on stiff ODEs it is up to 80x slower than an implicit integrator.
- Real-time data plane snapshot publication (`publish!`) still has heap allocation, so there is a risk of hard real-time GC jitter.

## Sources
- https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/executor.jl
- https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/store.jl
- https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/stepper.jl
- https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/dataplane.jl
- https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/linearize.jl
- https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/precompile.jl
- https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/test/test_executor.jl
- https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/design/reports/20261210_pathsim_comparison/report.md
