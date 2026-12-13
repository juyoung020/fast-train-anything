# Precompile representative calls (bode/step/feedback/minreal etc.) with PrecompileTools (`precompile-workload`)

- Category: `jit-compilation`
- Bottleneck: `developer-time`, `measurement-error`, `recompilation`
- Repositories: 9

Also known as: Cut first-call latency with a PrecompileTools workload / Precompile representative calls like bode/step/feedback/minreal via PrecompileTools / Precompile representative closed-loop sim, trim and linearization workloads into the package image with PrecompileTools / Precompile representative non-stiff (Tsit5) and stiff (Rodas5P, Robertson) solves / PrecompileTools workload + eval_expression to precompile even generated functions / Reduce first-call compile latency with a PrecompileTools workload / Reduce first-call latency (TTFX) by precompiling a representative workload with PrecompileTools / Reduce first-call latency (TTFX) with a PrecompileTools workload / Reuse the max-autotune compiled model across runs; first run warms up compilation with fake labels

## Cases

### [JuliaControl/ControlSystems.jl](../../analyses/JuliaControl__ControlSystems.jl.md)

- Evidence: [lib/ControlSystemsBase/src/precompilation.jl · @compile_workload](https://github.com/JuliaControl/ControlSystems.jl/blob/ed87b31bf2e7cccdf66f6ba2054e574ccc0405a8/lib/ControlSystemsBase/src/precompilation.jl)
- Use in training: Removes first-call compile latency.

### [JuliaControl/ModelPredictiveControl.jl](../../analyses/JuliaControl__ModelPredictiveControl.jl.md)

- Evidence: [src/precompile.jl · @compile_workload](https://github.com/JuliaControl/ModelPredictiveControl.jl/blob/6542fb7638d9ff793c30af873b38ed64c6716592/src/precompile.jl)
- Use in training: Julia-based training tools precompile representative calls to remove first-step JIT waits.

### [KellerJordan/cifar10-airbench](../../analyses/KellerJordan__cifar10-airbench.md)

- Evidence: [airbench94_muon.py · __main__ (main('warmup', model))](https://github.com/KellerJordan/cifar10-airbench/blob/4c1b6d1e3889b037efadcfd5c0ea65b246592362/airbench94_muon.py)
- Use in training: Compile only once across repeated experiments (seed sweeps, HPO).
- Pitfalls: warmup run uses random labels — only spends data-independent compile time

```
model.compile(mode="max-autotune")
main("warmup", model)
accs = torch.tensor([main(run, model) for run in range(200)])
```

### [OpenSourceAWE/VortexStepMethod.jl](../../analyses/OpenSourceAWE__VortexStepMethod.jl.md)

- Evidence: [src/precompile.jl · @setup_workload / @compile_workload](https://github.com/OpenSourceAWE/VortexStepMethod.jl/blob/07c49672b5aac6a45081fd52daae239080a23df3/src/precompile.jl)
- Use in training: For Julia/JAX environments, precompile with representative inputs to remove training startup delay.
- Pitfalls: Comment - only a minimal workload is precompiled to avoid a segfault

### [SciML/DifferentialEquations.jl](../../analyses/SciML__DifferentialEquations.jl.md)

- Evidence: [src/DifferentialEquations.jl · @setup_workload / @compile_workload](https://github.com/SciML/DifferentialEquations.jl/blob/315408726434ae798ed778f76f15b143adccbda5/src/DifferentialEquations.jl)
- Use in training: Julia-based sim environments precompile representative stiff/non-stiff solves to reduce training startup delay.
- Pitfalls: Specialization for each user RHS function type still happens on the first call

```
@compile_workload begin
    solve(scalar_problem, Tsit5())
    solve(stiff_problem, Rodas5P())
end
```

### [SciML/FiniteVolumeMethod1D.jl](../../analyses/SciML__FiniteVolumeMethod1D.jl.md)

- Evidence: [src/precompilation.jl · @setup_workload / @compile_workload](https://github.com/SciML/FiniteVolumeMethod1D.jl/blob/a6e46229a6f9263e4bb2fe26836c2d5106d45ec3/src/precompilation.jl)
- Use in training: For environments written in JIT languages (Julia, JAX), precompile/cache with representative inputs to cut training startup delay.
- Pitfalls: User closure types differ every time, so that part still compiles on the first call

```
@compile_workload begin
    geom = FVMGeometry(mesh_points)
    bc_dir = BoundaryConditions(lhs = lhs_dir, rhs = rhs_dir)
    prob = FVMProblem(mesh_points, lhs_dir, rhs_dir; ...)
```

### [SciML/ModelingToolkit.jl](../../analyses/SciML__ModelingToolkit.jl.md)

- Evidence: [src/precompile.jl · @compile_workload](https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/src/precompile.jl), [docs/src/basics/Precompilation.md · eval_expression = true, eval_module = @__MODULE__](https://github.com/SciML/ModelingToolkit.jl/blob/a874c9604e6d7a5feb800c4f8a262ea8686bcff3/docs/src/basics/Precompilation.md)
- Use in training: Move first-call compilation (TTFX), which takes tens of seconds at every training-script start, into package precompilation to shorten the experiment iteration cycle.
- Pitfalls: By default RuntimeGeneratedFunctions avoid world-age problems but are not cached in the package image. To precompile, eval into the module with eval_expression=true

```
prob = ODEProblem(mtkcompile(sys), [x => 30.0], (0, 100), [],
    eval_expression = true, eval_module = @__MODULE__)
```

### [SciML/Optimization.jl](../../analyses/SciML__Optimization.jl.md)

- Evidence: [lib/OptimizationBase/src/precompilation.jl · @compile_workload](https://github.com/SciML/Optimization.jl/blob/cd8bddaba55893b48c13eef799ff6ae89c23fc61/lib/OptimizationBase/src/precompilation.jl)
- Use in training: In JIT-language training code, put representative work into package precompilation to reduce startup delay on every run.

### [e271828e/Redstone.jl](../../analyses/e271828e__Redstone.jl.md)

- Evidence: [src/precompile.jl · workload](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/precompile.jl), [src/precompile.jl · workload_loop](https://github.com/e271828e/Redstone.jl/blob/327a54d9d9a9b4efcf58b50bcd66619cdcab72ca/src/precompile.jl)
- Effect: claim: time to first result in a fresh process 1.5 s; source: design/reports/20261210_pathsim_comparison/report.md; conditions: Apple M4, Julia 1.13.4
- Use in training: Cache core integrator/trim/linearization paths at package build to cut repeated-experiment and worker startup latency (TTFX) in JIT-based simulators.
- Pitfalls: User-defined component types and Dual-enabled paths are not in the workload, so first use still pays compile cost

```
@setup_workload begin
    @compile_workload begin
        workload()
    end
end
```

