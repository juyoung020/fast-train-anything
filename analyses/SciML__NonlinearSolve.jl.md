# SciML/NonlinearSolve.jl analysis

- Repository: https://github.com/SciML/NonlinearSolve.jl
- Commit analyzed: `af09fe98e09c526e259b0dbae7bc321163f65b2d`
- Relevance: `core`
- Fields: `math-optimization`, `ode-dae`, `linear-algebra-lib`, `gpu-programming`

## Summary

The monorepo of core nonlinear-equation and least-squares solvers of the Julia SciML ecosystem. Across the full spectrum, from a single large sparse/matrix-free system to solvers with small built-in GPU kernels that solve tens of thousands of parameter sets in parallel, it systematically implements allocation elimination, Jacobian/factorization reuse, suppression of JIT recompilation and automatic algorithm escalation.

## Key performance techniques

### 1. Adaptive Jacobian and LU factorization reuse (`jacobian-reuse-heuristic`)
- Evidence: [`lib/NonlinearSolveFirstOrder/src/jacobian_reuse.jl`](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveFirstOrder/src/jacobian_reuse.jl) (`JacobianReuse`, `JACOBIAN_REUSE_SIZE_CUTOFF`)
- The modified Newton policy is expressed as a concrete type, which keeps the runtime dimension comparison (`length(u) >= 16`) type-stable. It monitors the residual reduction rate (`max_residual_ratio = 0.1`) and the reuse count (`max_age = 10`), and automatically disables itself in `StatefulJacobianOperator` where internal state changes.

### 2. Eisenstat-Walker inexact Newton-Krylov (`eisenstat-walker-inexact-newton`) & matrix-free solve (`matrix-free-newton-krylov`)
- Evidence: [`lib/NonlinearSolveFirstOrder/src/eisenstat_walker.jl`](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveFirstOrder/src/eisenstat_walker.jl) (`EisenstatWalkerForcing2`), [`lib/NonlinearSolveBase/src/jacobian.jl`](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveBase/src/jacobian.jl) (`construct_jacobian_cache`)
- If the iterative linear solver does not require a concrete matrix `A`, matrix construction is skipped with `JacobianOperator` (JVP/VJP based), and the linear tolerance η_k is adjusted according to the nonlinear residual ratio to prevent over-solving in early iterations.

### 3. Sparse Jacobian graph coloring (`jacobian-coloring`)
- Evidence: [`lib/NonlinearSolveBase/ext/NonlinearSolveBaseSparseMatrixColoringsExt.jl`](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveBase/ext/NonlinearSolveBaseSparseMatrixColoringsExt.jl) (`select_fastest_coloring_algorithm`)
- If the user supplies `colorvec`, `ConstantColoringAlgorithm` is selected, otherwise `GreedyColoringAlgorithm(LargestFirst())`, combined with `DifferentiationInterface.prepare_jacobian`, reducing the Jacobian evaluation cost from O(N) to the number of colors O(χ).

### 4. Owned-copy aliased in-place LU refactorization (`owned-alias-inplace-lu-refactor`)
- Evidence: [`lib/NonlinearSolveBase/src/linear_solve.jl`](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveBase/src/linear_solve.jl) (`construct_linear_solver`, `alias_A_for_refactorization`), [`lib/NonlinearSolveBase/src/jacobian.jl`](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveBase/src/jacobian.jl) (`FixedShapeJacobianDestination`)
- Only at initialization is its own buffer made once with `copy(A)` and passed to `LinearSolve` with `alias_A = true`; after that, each refactorization does `copyto!` followed by in-place `lu!`. This preserves the caller's Jacobian buffer `J` (referenced afterwards by the trust region and line search) while removing the O(n^2) heap copy at every iteration.

### 5. Static-tuple poly-algorithm ladder and winner retention (`polyalgorithm-warm-retain`)
- Evidence: [`lib/NonlinearSolveBase/src/polyalg.jl`](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveBase/src/polyalg.jl) (`NonlinearSolvePolyAlgorithm`), [`src/poly_algs.jl`](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/src/poly_algs.jl) (`FastShortcutNonlinearPolyalg`), [`src/default.jl`](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/src/default.jl)
- If `u0_len <= 25`, start from `NewtonRaphson`; otherwise start from quasi-Newton (`Broyden`/`Klement`) and escalate to `TrustRegion`/`LevenbergMarquardt` on failure. Subcaches are created lazily, and `retain_best = true` remembers the last successful algorithm but searches again every 8 times.

### 6. Automatic de-specialization of `FunctionWrappers` (`type-erasure-despecialize`)
- Evidence: [`lib/NonlinearSolveBase/src/autospecialize.jl`](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveBase/src/autospecialize.jl) (`AutoSpecializeCallable`, `ParameterDespecializationWrapper`)
- Function and parameter types are erased to prevent recompilation, and for Enzyme AD or AD-based sparsity detection the wrapper is stripped with `get_raw_f` to keep compatibility.

### 7. `StaticArrays` + `KernelAbstractions` GPU single-kernel parameter sweep (`static-array-gpu-kernel-solve`)
- Evidence: [`lib/SimpleNonlinearSolve/src/SimpleNonlinearSolve.jl`](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/SimpleNonlinearSolve/src/SimpleNonlinearSolve.jl), [`docs/src/tutorials/nonlinear_solve_gpus.md`](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/docs/src/tutorials/nonlinear_solve_gpus.md) (`parallel_nonlinearsolve_kernel!`)
- When solving small systems of up to 200 equations over many parameters, instead of a chain of per-operation GPUArray kernels, an allocation-free `SimpleNonlinearSolve` + `StaticArrays` + `ImmutableNonlinearProblem` is compiled into a single `@kernel`, removing kernel launch overhead.

## Verification and allocation regression gate

- [`lib/NonlinearSolveBase/test/allocation_fastpaths.jl`](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveBase/test/allocation_fastpaths.jl): asserts that dense Jacobian cache evaluation, `reshape` of `FixedShapeJacobianDestination`, and `restructure` on the same buffer all allocate `0` bytes.
- [`lib/NonlinearSolveBase/test/lu_refactorization_allocs.jl`](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveBase/test/lu_refactorization_allocs.jl): tests that for n=50 dense refactorization the allocation is below `sizeof(A) ÷ 2` and the original `A` is not modified.
