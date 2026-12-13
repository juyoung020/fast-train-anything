# SimpleNonlinearSolve based on StaticArrays and ImmutableNonlinearProblem inside KernelAbstractions.@kern… (`static-array-gpu-kernel-solve`)

- Category: `kernel-structure`
- Bottleneck: `launch-overhead`, `memory-bandwidth`
- Repositories: 1

Also known as: Embed StaticArrays/ImmutableNonlinearProblem-based SimpleNonlinearSolve inside a single KernelAbstractions.@kernel launch for GPU parallelization of large parameter sweeps

## Cases

### [SciML/NonlinearSolve.jl](../../analyses/SciML__NonlinearSolve.jl.md)

- Evidence: [lib/SimpleNonlinearSolve/src/SimpleNonlinearSolve.jl · AbstractSimpleNonlinearSolveAlgorithm](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/SimpleNonlinearSolve/src/SimpleNonlinearSolve.jl), [docs/src/tutorials/nonlinear_solve_gpus.md · parallel_nonlinearsolve_kernel!](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/docs/src/tutorials/nonlinear_solve_gpus.md)
- Use in training: When solving small nonlinear equilibria and implicit steps simultaneously for thousands to tens of thousands of parameters and initial conditions, removes the per-operation GPU kernel-call overhead with a single fused kernel.
- Pitfalls: Inside GPU kernels dynamic heap allocation and dynamic dispatch are forbidden, so only StaticArrays, ImmutableNonlinearProblem, Float32 and the SimpleNonlinearSolve family can be used, and it suits small systems of 200 equations or fewer

```
@kernel function parallel_nonlinearsolve_kernel!(result, @Const(prob), @Const(alg))
    i = @index(Global)
    prob_i = SciMLBase.remake(prob; p = prob.p[i])
    sol = NLS.solve(prob_i, alg)
    @inbounds result[i] = sol.u
end
```

