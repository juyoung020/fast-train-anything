# trixi-framework/Trixi.jl analysis

## Overview
A Julia adaptive high-order DG conservation-law solver (Euler, MHD, shallow water, etc.). Meshes: Tree/Structured/Unstructured/P4est/T8code. It maintains CPU threading and SIMD together with a KernelAbstractions GPU (CUDA/ROCm/Metal) backend, and has a very systematic performance-measurement culture. commit a86977a.

## Speed claims
No fixed numbers published. Performance is measured with the PID metric and managed with thresholds against CI history.

## Techniques
| Technique | Location | Gist |
|---|---|---|
| Lightweight thread pool | src/auxiliary/auxiliary.jl `@threaded` | Polyester `@batch` (bypasses the scheduler), serial with 1 thread |
| Allocation-free multidimensional reinterpretation | src/solvers/dg.jl `wrap_array` | flat u_ode → PtrArray with StaticInt sizes |
| Half of the symmetric two-point flux | src/solvers/dgsem_tree/dg_2d.jl `flux_differencing_kernel!` | Compute only ii>i, skip the zero diagonal |
| GPU cyclic half sweep | src/solvers/dgsem_p4est/dg_3d_gpu.jl | Cyclic offsets 1..N/2, exchange partner pairs through shared memory, antipode 1/2 for even N |
| Kernel variant selection | dgsem.jl HalfSweep/FullSweep/FullSweepGlobal, `Tuning` | Warn after checking 48/64 KiB shared memory and workgroup 1024 |
| Removing the reset kernel | src/solvers/dg_gpu.jl | A specialized volume kernel overwrites du with a set |
| Generated SIMD kernels | dgsem_structured/dg_3d_turbo.jl | `@generated` + `@turbo`, cons2turbo precomputation |
| FMA opt-in | `@muladd begin` (all hot files) | Julia's default has FMA off |
| inbounds after explicit checks | `@boundscheck check_axes` → `@inbounds` | Do not turn it off globally |
| FP32 GPU | docs/src/heterogeneous.md | f0 literals, dt=1 integer |
| PERK integration | time_integration/paired_explicit_runge_kutta | Stability-polynomial optimization (Convex+ECOS) |
| Entropy-based local stabilization | dgsem/calc_volume_integral.jl | Stabilizing integration only for elements with residual > 0 |

Key excerpt (GPU half sweep):
```julia
for offset in 1:half_nnodes
    weight = (even_nodes && offset == half_nnodes) ? 0.5f0 : 1.0f0
    ii = mod(i - 1 + offset, NNODES) + 1
    ... flux_local[v, i, j, k] = fluxtilde1[v]
    @synchronize
    iib = mod(i - 1 - offset, NNODES) + 1
    du_local += (weight*D[i,ii])*fluxtilde1 + (weight*D[i,iib])*flux_local[:, iib, j, k]
    @synchronize
end
```
Use in training: when dividing intra-entity pair interactions among blocks, use cyclic offsets instead of a triangular loop (a different iteration count per thread) → even load, with fluxes passed to the partner through shared memory.

## Verification and measurement
- PID = t_wall·ranks·threads/(DOF·RHS calls), time/DOF/RHS (RHS only). Analysis-callback time is excluded and the first PID is discarded.
- `.github/hpc-benchmark.yml`: "GPU * PID" 120 % warning / 200 % failure, "* PID" 130 % / 200 %.
- PkgBenchmark judge vs main, rhs! median and allocation comparison with BenchmarkTools.
- GPU benchmark: tspan 1e-14 warm-up (both Float64 and Float32), maxiters 50, metrics.out JSON.
- Elixir error-regression tests, convergence order.

## Anti-patterns
- Global `--check-bounds=no`.
- PtrArray + Threads.@threads → a random delay of exactly 5 seconds.
- GPU timer synchronization left in production runs.

## Sources
- https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/auxiliary/auxiliary.jl
- https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dg.jl
- https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dg_gpu.jl
- https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dgsem_tree/dg_2d.jl
- https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dgsem_p4est/dg_3d_gpu.jl
- https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dgsem_structured/dg_3d_turbo.jl
- https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dgsem/calc_volume_integral.jl
- https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/docs/src/performance.md
- https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/docs/src/heterogeneous.md
- https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/.github/hpc-benchmark.yml
- https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/benchmark/CUDA/run.jl
