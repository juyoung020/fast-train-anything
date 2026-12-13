# SciML/ModelingToolkit.jl analysis

- Commit: a874c9604e6d7a5feb800c4f8a262ea8686bcff3 / 1.7k stars / Julia
- relevance: core (a symbolic-numeric compiler that compiles simulation models into a "form that solves fast")

## Overview
A DAE built from acausal component connections is reduced by `mtkcompile` through structural transformations (alias elimination → Pantelides index reduction → tearing/state selection), and the RHS, Jacobian and initialization problem of the reduced system are generated as Julia code. The speed comes from "solving the same physics with fewer unknowns and a better structure".

## Speed claims
| Item | Value |
|---|---|
| README | "automatically generate fast functions ... Jacobians and Hessians ... automatically sparsifying and parallelizing", no numbers |
| Benchmarks | Only the `benchmark/benchmarks.jl` entries exist, and no result numbers are in the repository |

## Techniques
### 1. Reducing unknowns by structural transformation (problem-structure)
- Bottleneck: integrating a large DAE implicitly as is requires a large Newton solve at every step.
- Location: `src/structural_transformation/symbolics_tearing.jl` `LinearBlockTearing`, `src/systems/alias_elimination.jl`, `pantelides.jl`.
- Key finding: tearing a large **linear** SCC lets the rest be expressed recursively with a few iteration variables, but the condition number worsens exponentially with block size. Therefore linear blocks larger than `max_linear_scc_tearing` are not torn but handed whole to the nonlinear solver (linear solve).
- Use in training: if the training environment dynamics have constraints (DAE), convert to a structurally transformed ODE and then move its RHS to a GPU kernel or similar.

### 2. SCC block nonlinear solve
- `src/problems/sccnonlinearproblem.jl`: splits a large nonlinear system into strongly connected components and solves them in order, copying the earlier block's solution into the `p.caches` buffer (`__explicitfun_copy_states_helper`) to pass to later blocks.
- Useful in training loops that repeat trim/initialization at every reset.

### 3. Analytic sparse Jacobian code generation
```julia
for ieq in 1:neqs
    for ivar in 𝑠neighbors(graph, ieq)
        nivar = get(var2idx, ivar, 0); nivar == 0 && continue
        push!(I, ieq); push!(J, nivar)
return sparse(I, J, true, neqs, neqs)
```
- The sparsity pattern is extracted directly from the tearing graph, obtaining the pattern without symbolic differentiation. If the number of equations differs from the graph (extra pass), it safely gives up.
- With `jac=true, sparse=true`, the Brusselator 2D (N=32) example uses the analytic sparse Jacobian (`docs/src/examples/sparse_jacobians.md`).

### 4. SemilinearODE splitting (A·x + xᵀBx + C)
- `calculate_semiquadratic_form` decomposes the RHS into linear, quadratic and remainder; the linear part becomes a constant-matrix parameter and the rest is handed to an IMEX integrator as a SplitFunction.

### 5. Precompilation and handling of generated functions
- Default is RuntimeGeneratedFunctions (avoids world-age issues). To cache in a package image, `eval_expression=true, eval_module=@__MODULE__`.
- `GeneratedFunctionOptions{expression, wrap_gfw}` is made a type parameter so the generator branch is handled statically (`codegen_utils.jl`).

### 6. Per-type parameter buffers
- `IndexCache` splits the buffers into tunable/constant/discrete/nonnumeric/caches, and AD handles only the flat tunable vector.

## Verification and measurement
- Many `test/scc_*_regression.jl`, `test/structural_transformation/tearing.jl`.
- `.github/workflows/benchmark.yml`: base and head of the PR are checked out separately for a benchmark comparison comment (julia 1, lts). The first call is made before benchmarking to remove compile time.

## Anti-patterns
- Calling immediately after `eval` inside a function → world-age error (stated in the documentation).
- Tearing a large linear block → condition number explosion (code comment).

## Sources
- https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/src/structural_transformation/symbolics_tearing.jl
- https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/src/problems/sccnonlinearproblem.jl
- https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/src/systems/codegen.jl
- https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/lib/ModelingToolkitBase/src/systems/index_cache.jl
- https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/docs/src/basics/Precompilation.md
- https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/benchmark/benchmarks.jl
- https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/.github/workflows/benchmark.yml
