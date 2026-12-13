# SciML/DifferentialEquations.jl

## Overview
A meta-package re-exporting SciMLBase and OrdinaryDiffEq. The repository code is a single file `src/DifferentialEquations.jl` (re-exports + precompile workload) and a benchmark suite. relevance: partial: the real solver speedups are in the lower-level repositories.

## Speed claims
| Content | Source |
|---|---|
| v7.0 re-export cleanup roughly halves dependencies and using time | NEWS.md |
The "fastest"-type claims in the README are only a link to SciMLBenchmarks.jl (no numbers).

## Techniques
1. **PrecompileTools workload**: precompile a scalar ODE (Tsit5) + Robertson stiff problem (Rodas5P).
2. **Reduced load time through fewer dependencies** (v7.0).
3. **Benchmark the default automatic algorithm selection** side by side with explicit algorithms.
4. **Benchmark SUITE**: Lotka/Lorenz/ensemble of 100 trajectories, PR workflow.

## Use in training
In training with many workers, import and JIT costs multiply, so minimize dependencies and precompile a representative workload.

## Sources
- https://github.com/SciML/DifferentialEquations.jl/blob/315408726434ae798ed778f76f15b143adccbda5/src/DifferentialEquations.jl
- https://github.com/SciML/DifferentialEquations.jl/blob/315408726434ae798ed778f76f15b143adccbda5/NEWS.md
- https://github.com/SciML/DifferentialEquations.jl/blob/315408726434ae798ed778f76f15b143adccbda5/benchmark/benchmarks.jl
