# Static-tuple polyalgorithm ladder escalating fast quasi-Newton → robust trust region, remembering the successful algorithm (retain_best) (`polyalgorithm-warm-retain`)

- Category: `algo-selection`
- Bottleneck: `iteration-count`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Static-tuple polyalgorithm ladder that escalates from fast quasi-Newton to robust trust region and remembers the successful algorithm (retain_best)

## Cases

### [SciML/NonlinearSolve.jl](../../analyses/SciML__NonlinearSolve.jl.md)

- Evidence: [lib/NonlinearSolveBase/src/polyalg.jl · NonlinearSolvePolyAlgorithm](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveBase/src/polyalg.jl), [src/poly_algs.jl · FastShortcutNonlinearPolyalg](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/src/poly_algs.jl), [src/default.jl · SciMLBase.__solve](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/src/default.jl)
- Use in training: In simulations and DAE initialization where problem difficulty changes per step, easy steps pass with the fast method and only hard steps switch automatically to trust region/LM.
- Pitfalls: Evaluation cost can be wasted until the first fast algorithm diverges, so for repeated-call workloads the retain_best cache and an appropriate u0_len branch matter

```
start_index = u0_len !== nothing ? (u0_len ≤ 25 ? 3 : 1) : 1
# retain_best = true remembers winning subalgorithm across reinit! and re-probes every 8th solve
```

