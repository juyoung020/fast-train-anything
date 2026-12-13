# Pass alias_A=true on an owned buffer copied once, so dense LU refactorization runs in place (lu!), removing O(n^2) per-iteration allocation (`owned-alias-inplace-lu-refactor`)

- Category: `memory-layout`
- Bottleneck: `memory-bandwidth`, `memory-capacity`
- Repositories: 1

Also known as: Pass alias_A=true to an owned buffer copied once initially so later dense LU refactorization is done in place (lu!), removing O(n^2) allocation every iteration

## Cases

### [SciML/NonlinearSolve.jl](../../analyses/SciML__NonlinearSolve.jl.md)

- Evidence: [lib/NonlinearSolveBase/src/linear_solve.jl · construct_linear_solver](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveBase/src/linear_solve.jl), [lib/NonlinearSolveBase/src/linear_solve.jl · alias_A_for_refactorization](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveBase/src/linear_solve.jl), [lib/NonlinearSolveBase/src/jacobian.jl · FixedShapeJacobianDestination](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveBase/src/jacobian.jl)
- Use in training: Removes the per-iteration heap allocations from linear-solver refactorization and Jacobian reshape inside the Newton loop to eliminate GC pressure and latency variance.
- Pitfalls: In-place lu! destroys the buffer, so full update with copyto! in set_lincache_A! must be guaranteed before every refactorization, and below LinearSolve 4.2 the allocation-saving path is disabled

```
elseif alias_A_for_refactorization(linsolve, A)
    linprob = LinearProblem(copy(A), b, LinearSolveParameters(u_fixed, p); u0 = u_cache)
    alias = LinearAliasSpecifier(alias_A = true, alias_b = false)
```

