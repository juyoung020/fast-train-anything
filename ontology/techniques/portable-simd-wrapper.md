# Per-intrinsic emulation: simde_mm_add_ps maps to _mm_add_ps on x86 (`portable-simd-wrapper`)

- Category: `simd-intrinsics`
- Bottleneck: `developer-time`, `instruction-throughput`, `memory-bandwidth`
- Repositories: 6

Also known as: ARM NEON float32x4 Adam (vfmaq_f32, vsqrtq_f32, vdivq_f32), fp16 converted on load via vcvt_f32_f16, OpenMP per TILE, scalar tail / Aligned fixed-length Array<Scalar,N> expression templates for compiler auto-vectorization, with length 1 in reverse-mode AD / CPU optimizer defining SIMD_LOAD/FMA/SQRT macros per AVX512/AVX256/NEON, with span (1/4/8) unrolled templates and tails falling back to narrower spans / Intrinsic-level emulation - simde_mm_add_ps becomes _mm_add_ps on x86, vaddq_f32 on Arm, equivalent instructions on WASM/AltiVec/LSX, and otherwise a vector extension or a SIMDE_VECTORIZE scalar loop / Portable SIMD op set expressing lane type/count via tags (d) (Load/MulAdd/FirstN …); length-agnostic design so SVE/RVV share the same code / batch<T, A> value type + requires_arch<A> tag dispatch to select the per-ISA kernel at overload-resolution time, falling back to the common implementation

## Cases

### [deepspeedai/DeepSpeed](../../analyses/deepspeedai__DeepSpeed.md)

- Evidence: [csrc/includes/simd.h · SIMD_FMA / SIMD_WIDTH / ROUND_DOWN](https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/csrc/includes/simd.h), [csrc/includes/cpu_adam.h · Adam_Optimizer::Step_AVX<span> / Step_SVE / Step_RVV](https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/csrc/includes/cpu_adam.h), [csrc/adam/cpu_adam_impl.cpp · Step_8 → Step_4 → Step_1](https://github.com/deepspeedai/DeepSpeed/blob/6f3c014ccf6c627cd5df7e959a13aeaccbc5e833/csrc/adam/cpu_adam_impl.cpp)
- Use in training: When offloading the optimizer to CPU, it needs AVX512/NEON fused Adam to keep pace with GPU compute.
- Pitfalls: Splits OpenMP parallel regions by TILE=128M-element tiles.
- Pitfalls: BF16 conversion implemented manually with integer shift, rounding bias (0x7fff+lsb) and NaN mask.

```
new_rounded_size = ROUND_DOWN(_param_size, SIMD_WIDTH * span);
for (size_t t = 0; t < new_rounded_size; t += TILE) {
#pragma omp parallel for if (parallel)
  for (size_t i = t; i < offset; i += SIMD_WIDTH * span) {
    simd_load<span>(grad_4, grads + i);
    simd_fma<span>(momentum_4, grad_4, betta1_minus1_4, momentum_4);
    simd_sqrt<span>(grad_4, variance_4);
```

### [google/highway](../../analyses/google__highway.md)

- Evidence: [g3doc/quick_reference.md · op list](https://github.com/google/highway/blob/0726824ed51f0703729a438b56a4d58a0337be3c/g3doc/quick_reference.md), [g3doc/design_philosophy.md · design principles](https://github.com/google/highway/blob/0726824ed51f0703729a438b56a4d58a0337be3c/g3doc/design_philosophy.md)
- Use in training: Write CPU path kernels once instead of per ISA, used on both NEON (Graviton/Apple) and x86 servers
- Pitfalls: Lanes(d) is a runtime value on SVE/RVV; never assume a compile-time constant

### [hpcaitech/ColossalAI](../../analyses/hpcaitech__ColossalAI.md)

- Evidence: [extensions/csrc/kernel/arm/cpu_adam_arm.cpp · AdamOptimizer::Step_1](https://github.com/hpcaitech/ColossalAI/blob/5c50b03a0f770adb0accb193d1e44ba3f82bd0b4/extensions/csrc/kernel/arm/cpu_adam_arm.cpp), [extensions/csrc/kernel/arm/cpu_adam_arm.h · simd_load_offset / simd_store_offset](https://github.com/hpcaitech/ColossalAI/blob/5c50b03a0f770adb0accb193d1e44ba3f82bd0b4/extensions/csrc/kernel/arm/cpu_adam_arm.h)
- Use in training: NEON template for elementwise optimizer/postprocessing loops on ARM boards (Pi, Jetson CPU).
- Pitfalls: bf16 path commented out (unsupported).
- Pitfalls: no span unrolling so lower ILP than DeepSpeed (inferred).

```
momentum_4 = vmulq_f32(momentum_4, betta1_4);
momentum_4 = vfmaq_f32(momentum_4, grad_4, betta1_minus1_4);
variance_4 = vfmaq_f32(variance_4, grad_4, betta2_minus1_4);
grad_4 = vsqrtq_f32(variance_4);
grad_4 = vfmaq_f32(eps_4, grad_4, bias2_sqrt);
grad_4 = vdivq_f32(momentum_4, grad_4);
```

### [simd-everywhere/simde](../../analyses/simd-everywhere__simde.md)

- Evidence: [simde/x86/sse.h · simde_mm_add_ps](https://github.com/simd-everywhere/simde/blob/761ea13f05fb401b0ebb2c5a216b56e12de2cac1/simde/x86/sse.h)
- Use in training: When moving preprocessing and sim code written in x86-only SIMD to Arm training nodes, first build as is, then replace only the top profiled functions with native NEON
- Pitfalls: Instructions without a 1:1 mapping (_mm_movemask_epi8, shuffles, etc.) unfold into several instructions on Arm and are slow - the README too recommends gradually moving hotspots to native intrinsics
- Pitfalls: Using _mm_* names as is via SIMDE_ENABLE_NATIVE_ALIASES conflicts when included together with native headers
- Pitfalls: Fallback loops are fast only with -O2 or higher + auto-vectorization on (README)

```
#if defined(SIMDE_X86_SSE_NATIVE)
  return _mm_add_ps(a, b);
#else ...
  #if defined(SIMDE_ARM_NEON_A32V7_NATIVE)
    r_.neon_f32 = vaddq_f32(a_.neon_f32, b_.neon_f32);
  #elif defined(SIMDE_VECTOR_SUBSCRIPT_OPS)
    r_.f32 = a_.f32 + b_.f32;
  #else
    SIMDE_VECTORIZE for (...) r_.f32[i] = a_.f32[i] + b_.f32[i];
```

### [su2code/SU2](../../analyses/su2code__SU2.md)

- Evidence: [Common/include/parallelization/vectorization.hpp · Array / preferredLen](https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/Common/include/parallelization/vectorization.hpp)
- Use in training: Writing CPU environment steps with SIMD types that bundle several entities lets the same code switch between scalar and vector builds
- Pitfalls: Raising SIMD width in reverse-mode AD increases pre-accumulation time with no gain

```
#ifdef CODI_REVERSE_TYPE
  /*--- Use a SIMD size of 1 for reverse AD, larger sizes increase
   * the pre-accumulation time with no performance benefit. ---*/
  return 1;
#else
  return PREFERRED_SIZE / sizeof(passivedouble);
```

### [xtensor-stack/xsimd](../../analyses/xtensor-stack__xsimd.md)

- Evidence: [include/xsimd/arch/xsimd_neon.hpp · broadcast(T val, requires_arch<neon>)](https://github.com/xtensor-stack/xsimd/blob/4ed4186e6a402ae5908918a4ad29415be7866664/include/xsimd/arch/xsimd_neon.hpp), [include/xsimd/arch/xsimd_common.hpp · common fallback](https://github.com/xtensor-stack/xsimd/blob/4ed4186e6a402ae5908918a4ad29415be7866664/include/xsimd/arch/xsimd_common.hpp)
- Use in training: Write C++ extensions for training data augmentation and observation preprocessing with one type shared by x86 servers and Arm nodes
- Pitfalls: Resolution follows the architecture inheritance chain (neon64 -> neon -> common), so if an implementation is missing on the higher ISA it silently falls to the slow common path

```
XSIMD_INLINE batch<T, A> broadcast(T val, requires_arch<neon>) noexcept
```

