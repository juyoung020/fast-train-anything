# Dimensions and settings as compile-time constants (`compile-time-dims`)

- Category: `registers-occupancy`
- Bottleneck: `branch-divergence`, `correctness-risk`, `instruction-throughput`, `memory-roundtrip`, `register-pressure`
- Repositories: 11

Also known as: All tile sizes as template constants + __launch_bounds__ / Bake DIM in as a compile-time constant so state stays register-resident / Bake dimensions, variable counts and precision in as template constants for full unrolling / Block-size template argument + __launch_bounds__ / CRTP + compile-time dimension and derivative-order template arguments, branches removed with if constexpr / Element type as a template argument (if constexpr) / Fix the engine count, path count and flow count with constexpr + static_assert (power of 2) / Generate an instance file per combination (dtype, index type, sorted or not, maxtopk, thread count, occupancy, B, B2, TMA stages), with target occupancy in __launch_bounds__ / Make variable count and node count compile-time constants with StaticInt/Val / Tile size, stage count and group size as template constants, instantiating only useful combos / Tile, stage, MMA shape and swizzle choice as comptime parameters, with asserts validating the layout (register address space, static stride)

## Cases

### [DLR-AMR/t8code](../../analyses/DLR-AMR__t8code.md)

- Evidence: [src/t8_schemes/t8_standalone/t8_standalone_implementation.hxx · template <t8_eclass TEclass> struct t8_standalone_scheme](https://github.com/DLR-AMR/t8code/blob/4d2175a38868a7a75c6ec83460230e615d0ba47a/src/t8_schemes/t8_standalone/t8_standalone_implementation.hxx)
- Use in training: Remove per-entity-type branches via template specialization so inner loops are constant-folded

### [ECLIPSE-AI4Science/gradsolve](../../analyses/ECLIPSE-AI4Science__gradsolve.md)

- Evidence: [gradsolve/cuda/kernels/tsit5_template.cu.in · #define DIM @D@](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/cuda/kernels/tsit5_template.cu.in), [gradsolve/dispatch.py · NVAR_CEILING = 64, DECISION_MAP](https://github.com/ECLIPSE-AI4Science/gradsolve/blob/fa72af0938ac48f51a1fab2283d0197f9a5874e5/gradsolve/dispatch.py)
- Use in training: Make env state dimension a template constant to keep it in registers, and check spills via kernel attributes.
- Pitfalls: Only dim <= 64 routes to the fused kernel (no spills); larger goes to another engine

```
// One trajectory, register/stack-resident state (DIM a compile-time literal so ptxas keeps
real y[DIM], k1[DIM], k2[DIM], k3[DIM], k4[DIM], k5[DIM], k6[DIM], k7[DIM], s[DIM], y5[DIM];
```

### [IST-DASLab/marlin](../../analyses/IST-DASLab__marlin.md)

- Evidence: [marlin/marlin_cuda_kernel.cu · CALL_IF / marlin_cuda](https://github.com/IST-DASLab/marlin/blob/1f25790bdd49fba53106164a24666dade68d7c90/marlin/marlin_cuda_kernel.cu)
- Use in training: Fix kernel config via templates and build only shapes actually used, controlling both compile time and registers
- Pitfalls: #pragma unroll must make all Vec<T,n> indices compile-time constants to stay in registers (else spill to local memory)

```
// For compilation speed, we only define the kernel configurations that have seemed useful
CALL_IF(1,  8,  8, -1)
CALL_IF(1, 16,  4, -1)
CALL_IF(4, 16,  4,  8)
```

### [PatWie/CppNumericalSolvers](../../analyses/PatWie__CppNumericalSolvers.md)

- Evidence: [include/cppoptlib/function_base.h · FunctionCRTP](https://github.com/PatWie/CppNumericalSolvers/blob/a675d14e43492a409bdd4df9621915f86afcbccd/include/cppoptlib/function_base.h), [include/cppoptlib/function_expressions.h · FunctionExpr](https://github.com/PatWie/CppNumericalSolvers/blob/a675d14e43492a409bdd4df9621915f86afcbccd/include/cppoptlib/function_expressions.h)
- Use in training: For small fixed-size problems, give dimensions as compile-time constants so Eigen fixed-size matrices (stack, unrolled) are used.

```
class My3D : public cppoptlib::function::FunctionCRTP<
    My3D, double, cppoptlib::function::DifferentiabilityMode::Second, 3> { ... };
```

### [PyFR/PyFR](../../analyses/PyFR__PyFR.md)

- Evidence: [pyfr/backends/base/makoutil.py · array, dot](https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/backends/base/makoutil.py)
- Use in training: Put observation dimension and agent count in as constants to unroll loops and keep them in registers

### [deepseek-ai/DeepSelect](../../analyses/deepseek-ai__DeepSelect.md)

- Evidence: [csrc/cuda_kernels/v3/instantiations · value_bf16_..._maxtopk_512_numthreads_256_occupancy_2_b_4096_b2_4096_tma_4.cu](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/v3/instantiations)
- Use in training: Fix register/shared-memory budgets with shape-specialized instances.

### [modular/modular](../../analyses/modular__modular.md)

- Evidence: [max/kernels/src/linalg/matmul/gpu/_multistage_gemm_gpu.mojo · multistage_mma / _pack_c_frags_as_a_frags](https://github.com/modular/modular/blob/f15175c6a84bc36b2b1946131084757be87c7980/max/kernels/src/linalg/matmul/gpu/_multistage_gemm_gpu.mojo)
- Use in training: Bake the kernel's register-residency assumptions into compile-time asserts to prevent spill regressions during refactoring

```
comptime assert src.address_space == .local, "src must be in registers"
comptime assert dst.dtype.is_half_float() and src.dtype == .float32
comptime assert dst.static_stride[1] == 1 and src.static_stride[1] == 1
```

### [samayala22/tinyvlm](../../analyses/samayala22__tinyvlm.md)

- Evidence: [vlm/backends/cuda/include/vlm_backend_cuda_kernels.cuh · template<i32 X, i32 Y, i32 Z> __launch_bounds__(X*Y*Z)](https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/vlm/backends/cuda/include/vlm_backend_cuda_kernels.cuh)
- Use in training: With the kernel block size as a compile-time constant, the compiler fits register allocation.

### [siboehm/SGEMM_CUDA](../../analyses/siboehm__SGEMM_CUDA.md)

- Evidence: [src/kernels/10_kernel_warptiling.cuh · sgemmWarptiling template](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels/10_kernel_warptiling.cuh)
- Use in training: Bake entity-state sizes and step counts in as template constants so they become register arrays
- Pitfalls: If not constants, the threadResults array spills to local memory

```
template <const int BM, const int BN, const int BK, const int WM, const int WN,
          const int WNITER, const int TM, const int TN, const int NUM_THREADS>
__global__ void __launch_bounds__(NUM_THREADS) sgemmWarptiling(...)
```

### [trixi-framework/Trixi.jl](../../analyses/trixi-framework__Trixi.jl.md)

- Evidence: [src/solvers/dg.jl · StaticInt(nnodes(dg))](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dg.jl), [src/solvers/dgsem_structured/dg_3d_turbo.jl · ::Val{NTURBO}, ::Val{NVARS}](https://github.com/trixi-framework/Trixi.jl/blob/a86977aa32c6f896f71bb960e0736ed5a9c3220e/src/solvers/dgsem_structured/dg_3d_turbo.jl)
- Use in training: Fix state dimension and step count as templates/constants to fully unroll loops
- Pitfalls: FDSBP has a runtime node count so StaticInt is not applied (type instability)

### [uccl-project/uccl](../../analyses/uccl-project__uccl.md)

- Evidence: [collective/efa/transport_config.h · static_assert(is_power_of_two(kMaxPathHistoryPerEngine))](https://github.com/uccl-project/uccl/blob/0f9e06ff3efaaee95a11bf59cd247ccc6288a783/collective/efa/transport_config.h)
- Use in training: Set ring-buffer sizes and so on as power-of-2 constants so remainder operations become masks

