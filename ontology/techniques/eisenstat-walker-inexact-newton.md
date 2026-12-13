# Eisenstat-Walker forcing term adaptively loosens Krylov linear solve tolerance to the nonlinear residual (`eisenstat-walker-inexact-newton`)

- Category: `convergence-control`
- Bottleneck: `iteration-count`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Adaptively relax the Krylov linear-solve tolerance to the nonlinear residual size with the Eisenstat-Walker forcing term

## Cases

### [SciML/NonlinearSolve.jl](../../analyses/SciML__NonlinearSolve.jl.md)

- Evidence: [lib/NonlinearSolveFirstOrder/src/eisenstat_walker.jl · EisenstatWalkerForcing2](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveFirstOrder/src/eisenstat_walker.jl)
- Use in training: In Newton-Krylov solves of large PDEs and implicit simulations, reduces unnecessary inner GMRES iterations in early iterations while keeping quadratic convergence speed at the end.
- Pitfalls: A forcing term that is too loose lowers Newton-direction accuracy and increases line-search failures, and one that is too strict over-solves in early iterations far from the solution

```
# η_k = γ * (||r_k|| / ||r_{k-1}||)^α with safeguard η_k = max(η_k, γ * η_{k-1}^α)
```

