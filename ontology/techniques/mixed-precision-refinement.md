# FP64 residual + FP32 iterations (`mixed-precision-refinement`)

- Category: `precision`
- Bottleneck: `fp64-throughput`, `memory-bandwidth`, `numerical-drift`
- Repositories: 4

Also known as: FP64 only for quantities needing precision (distance, delay, phase difference), FP32 for the rest / Linear-system matrix and preconditioner in su2mixedfloat (float), outer solution in double (USE_MIXED_PRECISION) / Outer CG and operator in f64, V-cycle preconditioner in f32 (most of the compute), dot products accumulate in f64 / Residual and update in FP64, matrix, preconditioner and Krylov in FP32 (MixedF32) or off-diagonal FP16 (MixedF16) + iterative refinement

## Cases

### [CNCKitchen/smartInfillGenerator](../../analyses/CNCKitchen__smartInfillGenerator.md)

- Evidence: [crates/filasim-core/src/mg.rs · Mg::solve (doc "Mixed-precision MGCG") / precondition (par::demote → v_cycle → par::promote)](https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/crates/filasim-core/src/mg.rs), [crates/filasim-core/src/par.rs · dot ("Dot product with f64 accumulation")](https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/crates/filasim-core/src/par.rs), [PHASE1_RESULTS.md · The one real bug found section (pure f32 gets stiffer as the grid is refined; mixed precision restores convergence at +20 % time)](https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/PHASE1_RESULTS.md)
- Effect: Textbook convergence restored at +20 % time
- Use in training: Keep most of an iterative solver's interior in f32 and only residuals and the outer loop in f64.
- Pitfalls: Pure f32 lets K*u cancellation noise cap accuracy. The bound worsens as κ ∝ (L/h)², guarded by a refinement convergence assertion

### [mberto79/XCALibre.jl](../../analyses/mberto79__XCALibre.jl.md)

- Evidence: [src/Solve/Solve_1_mixed_precision.jl · MixedF32, MixedF16, _attainable_rtol](https://github.com/mberto79/XCALibre.jl/blob/e22f1a32f6fcf8812041c7fd0b5d740a855e6c45/src/Solve/Solve_1_mixed_precision.jl)
- Use in training: Run the GPU sim's inner linear solve with FP32/FP16 storage and check only the residual in FP64 to cut memory traffic to half or less.
- Pitfalls: A single FP32 pass cannot reduce the residual below 1e-5 -> correction iterations up to rtol
- Pitfalls: F16 needs symmetric scaling to a unit diagonal, with the diagonal compensated in F32. On CPUs without native F16 it is slower than F32

```
_attainable_rtol(::MixedF32) = 1e-5
_attainable_rtol(::MixedF16) = 1e-3
# residual r = b - Ax and update x += d in mesh float type; Krylov/matrix/preconditioner Float32
```

### [radarsimx/radarsimpy](../../analyses/radarsimx__radarsimpy.md)

- Evidence: [benchmarks/precision_ab.py · module docstring - template types H(double)/L(float_t)](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/benchmarks/precision_ab.py), [src/radarsimpy/includes/type_def.pxd · ctypedef float float_t](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/src/radarsimpy/includes/type_def.pxd), [CHANGELOG.md · 15.5.0 Changed — mixed-precision math](https://github.com/radarsimx/radarsimpy/blob/ed8310e6a2c0d6d77675cc278e8413c08448d807/CHANGELOG.md)
- Effect: claim: mesh baseband about 4x, point target and interference GPU 1.1-2.6x CPU 1.05-4.4x; source: CHANGELOG.md; conditions: RTX 3050, result difference below -113 dBc
- Use in training: In sim state, keep only large absolute quantities (position, time, phase accumulation) in FP64/relative coordinates and the rest in FP32 - avoids the FP64 throughput limit of consumer GPUs
- Pitfalls: At 4 km range, the per-sample range increment (~5e-5 m) is smaller than a float ulp - keeping absolute range in FP32 breaks it (precision_ab.py comment)

```
the precision-critical ones (absolute range, delay, gate and the waveform
phase difference) use ``H``, everything else ``L``.
- ``ctypedef float float_t``   -> mixed precision (the default build)
- ``ctypedef double float_t``  -> all-FP64, the reference
```

### [su2code/SU2](../../analyses/su2code__SU2.md)

- Evidence: [Common/include/code_config.hpp · using su2mixedfloat = float (USE_MIXED_PRECISION)](https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/Common/include/code_config.hpp), [Common/include/linear_algebra/CSysSolve.hpp · LinSysSol_tmp.PassiveCopy](https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/Common/include/linear_algebra/CSysSolve.hpp)
- Use in training: For linear solves of implicit steps, keep the matrix in FP32 and compute nonlinear residuals in FP64 to halve bandwidth
- Pitfalls: Full single precision is forbidden in AD builds (USE_SINGLE_PRECISION unset)

