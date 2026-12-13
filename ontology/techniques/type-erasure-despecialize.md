# Auto-despecialization via FunctionWrappers (AutoSpecializeCallable) removes JIT recompiles on user function/parameter type changes (`type-erasure-despecialize`)

- Category: `jit-compilation`
- Bottleneck: `developer-time`, `recompilation`
- Repositories: 2

Also known as: Automatic de-specialization with FunctionWrappers (AutoSpecializeCallable) removes JIT recompilation when user function/parameter types change / Hide the objective-function type behind an Any field so solver and AD cache compilation is not redone per objective

## Cases

### [SciML/NonlinearSolve.jl](../../analyses/SciML__NonlinearSolve.jl.md)

- Evidence: [lib/NonlinearSolveBase/src/autospecialize.jl · AutoSpecializeCallable](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveBase/src/autospecialize.jl), [lib/NonlinearSolveBase/src/autospecialize.jl · ParameterDespecializationWrapper](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveBase/src/autospecialize.jl)
- Use in training: Greatly cuts first-run compile latency in modeling and optimization pipelines that dynamically generate various residual-function and parameter combinations.
- Pitfalls: Enzyme AD and AD-based sparsity detection cannot pass through the FunctionWrappers llvmcall boundary, so the wrapper must be removed with get_raw_f before the call
- Pitfalls: In tiny hot loops indirect-call overhead can arise, so choosing FullSpecialize is advantageous

```
if is_fw_wrapped(f.f) && (_uses_enzyme_ad(autodiff) || _uses_ad_sparsity_detector(autodiff))
    f = @set f.f = get_raw_f(f.f)
end
```

### [SciML/Optimization.jl](../../analyses/SciML__Optimization.jl.md)

- Evidence: [lib/OptimizationBase/src/despecialize.jl · DespecializedFunction](https://github.com/SciML/Optimization.jl/blob/cd8bddaba55893b48c13eef799ff6ae89c23fc61/lib/OptimizationBase/src/despecialize.jl)
- Use in training: When experimenting with frequently changed rewards and objectives, if compile (re-JIT) time exceeds run time, fix compilation to once with type erasure.
- Pitfalls: One dynamic dispatch per call, and an error if the return value is not eltype(x) (type assertion keeps inference)
- Pitfalls: FunctionWrapper is not used because argument conversion breaks in-place writes with view and dual types

```
# the functions (and, for AutoDespecialize, p) are hidden behind a field of type Any
# so the AD preparations and solver caches have the same types for
# every objective, at the cost of one dynamic dispatch per call.
```

