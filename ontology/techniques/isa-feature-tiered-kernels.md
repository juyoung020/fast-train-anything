# On llamafile_sgemm entry detect X86_HAVE(AVX/FMA/AVX2/AVX512F/VNNI/BF16...) and dispatch per-file builds (..._amd_avx2.cpp (`isa-feature-tiered-kernels`)

- Category: `simd-intrinsics`
- Bottleneck: `developer-time`, `instruction-throughput`
- Repositories: 13

Also known as: Choose the fastest possible implementation by compile-time macros (SIMDE_*_NATIVE) (not runtime dispatch) / DYNAMIC_ARCH - put kernel sets for several cores in one library and select the gotoblas function table at startup by CPUID/MIDR (configured by KERNEL.<core> files) / Each operator has pure C, DSP, MVE (and SME) variants selected by ISA features at compile/run time / Function multiversioning (target_version/target_clones) + __ARM_FEATURE_* macros for automatic per-feature kernel selection / Generate per-ISA symbols (_ZGV... vector ABI names) and a dispatcher with mkrename/mkdisp, fixing the function pointer by CPUID on first call / Keep scalar/AVX/AVX2/AVX-512 versions of the same function and select after CPU feature detection / On llamafile_sgemm entry, detect with X86_HAVE(AVX/FMA/AVX2/AVX512F/VNNI/BF16...) and pick the function compiled per file (..._amd_avx2.cpp, _zen4.cpp, _arm82.cpp) / Re-include the same source per target ISA to compile multiple times (HWY_TARGET_TOGGLE), pick the best target at runtime via HWY_DYNAMIC_DISPATCH / SIMD codelets (simd-support/simd-avx.h, simd-neon.h) built from the same generator output via per-ISA macros; the planner only considers codelets for supported ISAs / Select the haswell, icelake, westmere and arm64 implementations by runtime CPU detection (implementation.cpp) / gemm-config fills the kernel table from hardware_config arch_flags (AVX512AMX-FP16 → AVX512FP16 → SKX → AVX2 → FMA3) and core uarch, different kernels per big/little core (XNN_INIT_HMP_GEMM_UKERNEL) / lib DISPATCH macro + constructor attribute detects CPUID at startup (SPR/ICL/SKX/AVX2); disable via XSS_DISABLE_AVX512 env var / xsimd::dispatch<arch_list<avx2, sse2>>(functor) - compile a per-ISA translation unit separately with that flag and call at run time the highest version the CPU supports

## Cases

### [ARM-software/CMSIS-NN](../../analyses/ARM-software__CMSIS-NN.md)

- Evidence: [README.md · Current Operator Support](https://github.com/ARM-software/CMSIS-NN/blob/f71cc0028b81cfc68e9251368e0fc35d62cf15ff/README.md), [Source/NNSupportFunctions/arm_nn_mat_mult_nt_t_s8.c · #if defined(ARM_MATH_MVEI) / #elif defined(ARM_MATH_DSP)](https://github.com/ARM-software/CMSIS-NN/blob/f71cc0028b81cfc68e9251368e0fc35d62cf15ff/Source/NNSupportFunctions/arm_nn_mat_mult_nt_t_s8.c)
- Use in training: Keep a scalar reference CPU kernel plus SIMD variants and check them with the same tests
- Pitfalls: All variants must be bit-exact - test all three against the same reference

```
#if defined(ARM_MATH_MVEI)
    ... vector path
#elif defined(ARM_MATH_DSP)
    ... SMLAD path
#else
    ... pure C
```

### [ARM-software/acle](../../analyses/ARM-software__acle.md)

- Evidence: [main/acle.md · Function Multi Versioning: __attribute__((target_version(...))) / target_clones](https://github.com/ARM-software/acle/blob/6060ef0ad493b55d028ef1ccb8054dbdb6c9e6b6/main/acle.md), [main/design_documents/function-multi-versioning.md · Design document](https://github.com/ARM-software/acle/blob/6060ef0ad493b55d028ef1ccb8054dbdb6c9e6b6/main/design_documents/function-multi-versioning.md)
- Use in training: Ship one binary to ARM boards that differ in dotprod/i8mm/SVE support
- Pitfalls: A default variant is mandatory

```
int __attribute__((target_version("simd"))) f (int c = 1);
```

### [FFTW/fftw3](../../analyses/FFTW__fftw3.md)

- Evidence: [simd-support/simd-avx.h · AVX macros](https://github.com/FFTW/fftw3/blob/a7b679c528330cf6258253d6dcf5ec90552e6c93/simd-support/simd-avx.h), [simd-support/simd-neon.h · NEON macros](https://github.com/FFTW/fftw3/blob/a7b679c528330cf6258253d6dcf5ec90552e6c93/simd-support/simd-neon.h)
- Use in training: Target multiple ISAs from the same generated code by swapping only the macro layer

### [Mozilla-Ocho/llamafile](../../analyses/Mozilla-Ocho__llamafile.md)

- Evidence: [llamafile/sgemm.cpp · X86_HAVE(...) branch](https://github.com/Mozilla-Ocho/llamafile/blob/389ca81d4bdd5bfe0f2be86dfae3a05cb7606cff/llamafile/sgemm.cpp)
- Use in training: Single-binary distribution

### [OpenMathLib/OpenBLAS](../../analyses/OpenMathLib__OpenBLAS.md)

- Evidence: [driver/others/dynamic.c · gotoblas table selection](https://github.com/OpenMathLib/OpenBLAS/blob/603885ed3864ac951764dc752924fe206e21f274/driver/others/dynamic.c), [driver/others/dynamic_arm64.c · Arm core detection](https://github.com/OpenMathLib/OpenBLAS/blob/603885ed3864ac951764dc752924fe206e21f274/driver/others/dynamic_arm64.c), [kernel/arm64/KERNEL.NEOVERSEV1 · per-core kernel list](https://github.com/OpenMathLib/OpenBLAS/blob/603885ed3864ac951764dc752924fe206e21f274/kernel/arm64/KERNEL.NEOVERSEV1)
- Use in training: Deploy to a heterogeneous cluster with one container image
- Pitfalls: Can be forced with OPENBLAS_CORETYPE - a wrong detection gives a slow kernel

### [google/XNNPACK](../../analyses/google__XNNPACK.md)

- Evidence: [src/configs/gemm-config.c · xnn_init_hardware_config / XNN_INIT_HMP_GEMM_UKERNEL / xnn_uarch_cortex_a55](https://github.com/google/XNNPACK/blob/02219f6ad576c6f923871d1b9195f2c5fa006cac/src/configs/gemm-config.c)
- Use in training: Per-thread kernel selection on heterogeneous-core SoCs
- Pitfalls: Threads migrating between cores may run the wrong variant; HMP keys on the executing thread's current core

```
// UARCH 0 is big core.  1 is medium or little core.
switch (hardware_config->uarch[XNN_UARCH_INDEX]) {
  case xnn_uarch_cortex_a55:
    f16_gemm_config.minmax.gemm[XNN_MR_TO_INDEX(6)] = XNN_INIT_HMP_GEMM_UKERNEL(xnn_f16_gemm_minmax_ukernel_6x16__asm_aarch64_neonfp16arith_cortex_a55);
```

### [google/highway](../../analyses/google__highway.md)

- Evidence: [g3doc/impl_details.md · per-target include guard (HWY_TARGET_TOGGLE)](https://github.com/google/highway/blob/0726824ed51f0703729a438b56a4d58a0337be3c/g3doc/impl_details.md), [hwy/foreach_target.h · foreach_target](https://github.com/google/highway/blob/0726824ed51f0703729a438b56a4d58a0337be3c/hwy/foreach_target.h)
- Use in training: Ship training data preprocessing and CPU sim hot loops as one binary that auto-uses the host's best ISA (AVX-512/SVE)
- Pitfalls: README: if the compiler emits instructions outside the target, runtime dispatch hits SIGILL; do not write SIMD code outside per-target attribute regions (HWY_BEFORE_NAMESPACE)
- Pitfalls: AVX-512 downclocking: sort README measured small impact on single-core Skylake-X

```
#if defined(HWY_PATH_NAME_INL_H_) == defined(HWY_TARGET_TOGGLE)
// contents to include once per target
```

### [intel/optimization-manual](../../analyses/intel__optimization-manual.md)

- Evidence: [chap18/ex10/avx512_compress.c · scalar_compress / avx_compress / avx2_compress / avx512_compress](https://github.com/intel/optimization-manual/blob/8993291d54951e25617a47e8b345451db404cf2c/chap18/ex10/avx512_compress.c), [chap5/ex15/supports_avx2.s · supports_avx2 (cpuid)](https://github.com/intel/optimization-manual/blob/8993291d54951e25617a47e8b345451db404cf2c/chap5/ex15/supports_avx2.s)
- Use in training: Branch sim SIMD kernels by feature when deployment CPUs are mixed
- Pitfalls: Tests skip instructions missing on the running CPU — CI CPU model defines coverage

### [intel/x86-simd-sort](../../analyses/intel__x86-simd-sort.md)

- Evidence: [lib/x86simdsort.cpp · DISPATCH / XSS_ATTRIBUTE_CONSTRUCTOR / XSS_DISABLE_AVX512](https://github.com/intel/x86-simd-sort/blob/a96a61d788a4cfacb50d182052186a8c36da5269/lib/x86simdsort.cpp)
- Use in training: A single deployment binary

### [shibatch/sleef](../../analyses/shibatch__sleef.md)

- Evidence: [src/libm/mkdisp.c · dispatcher generator](https://github.com/shibatch/sleef/blob/7623d6cfa2712462880fa63a4d0f0b5f775d1a83/src/libm/mkdisp.c), [src/libm/dispavx.c.org · AVX dispatch template](https://github.com/shibatch/sleef/blob/7623d6cfa2712462880fa63a4d0f0b5f775d1a83/src/libm/dispavx.c.org)
- Use in training: Compiler auto-vectorization (OpenMP declare simd) can call SLEEF vector ABI names directly

### [simd-everywhere/simde](../../analyses/simd-everywhere__simde.md)

- Evidence: [simde/simde-features.h · SIMDE_X86_SSE_NATIVE / SIMDE_ARM_NEON_A32V7_NATIVE](https://github.com/simd-everywhere/simde/blob/761ea13f05fb401b0ebb2c5a216b56e12de2cac1/simde/simde-features.h)
- Use in training: Build with the target machine's -march stated explicitly
- Pitfalls: Based on compile flags
- Pitfalls: not the running machine's features - a low -march builds the fallback path

### [simdjson/simdjson](../../analyses/simdjson__simdjson.md)

- Evidence: [src/implementation.cpp · implementation selection](https://github.com/simdjson/simdjson/blob/0fd234a586ab04fd64b4e3e275503268df5dd194/src/implementation.cpp)
- Use in training: One deployed binary

### [xtensor-stack/xsimd](../../analyses/xtensor-stack__xsimd.md)

- Evidence: [docs/source/api/dispatching.rst · xsimd::dispatch](https://github.com/xtensor-stack/xsimd/blob/4ed4186e6a402ae5908918a4ad29415be7866664/docs/source/api/dispatching.rst), [test/doc/explicit_use_of_an_instruction_set_mean_tag_dispatch.cpp · tag dispatch example](https://github.com/xtensor-stack/xsimd/blob/4ed4186e6a402ae5908918a4ad29415be7866664/test/doc/explicit_use_of_an_instruction_set_mean_tag_dispatch.cpp)
- Use in training: Use the best ISA per cluster node with a single deployed binary
- Pitfalls: Each ISA version must be compiled in a separate cpp with that ISA flag (headers alone are not enough)

```
auto dispatched = xsimd::dispatch<xsimd::arch_list<xsimd::avx2, xsimd::sse2>>(sum{});
float res = dispatched(data, 17);
```

