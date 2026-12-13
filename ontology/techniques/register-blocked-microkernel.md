# Dispatch remaining m,n via (min(m,5)<<4)/min (`register-blocked-microkernel`)

- Category: `simd-intrinsics`
- Bottleneck: `cache-miss`, `compute-bound`, `instruction-throughput`, `latency-bound`, `low-occupancy`, `memory-bandwidth`, `register-pressure`
- Repositories: 15

Also known as: 12x8 FP32 GEMM in hand assembly (24 accumulators v8-v31, first k uses fmul to skip zero init) / 16x6 FMA microkernel - 2 vector loads of A x 6 scalar broadcasts of B = 12 ymm accumulators resident in registers / AArch64 assembly SGEMM - accumulate each row with 4 fmla v.4s, vB, vA.s[lane] (16 columns), loading A four at a time and broadcasting by lane / Accumulate a 4×4 block of C in 8 SSE2 __m128d registers; A via 2-element _mm_load_pd, B via loaddup broadcast / BRGeMM accumulator assignment - accm(ld_block, bd, ld) = max usable register - 1 - (bd*ld_block + ld), broadcast and load registers below that, and the remaining count decides bd_block x ld_block2 / CPU GEMM micro-kernel - A-element broadcast x B vector, ROWS x COLS vector accumulators (AVX2/AVX512/AMX/VNNI templates) / Each thread keeps a BM×BN output partial tile in registers and accumulates outer products along K; the partial-tile size is chosen at compile time by 75% utilization and arithmetic intensity / GEBP micro step — packet FMA into an MrPackets x NrCols accumulator array, unroll k 8 times and alternate even/odd stages between two accumulator sets (C/D) / Haswell d6x8 — 12 accumulators in ymm4-15 (6 rows × 2 vectors), ymm0/1 hold 2 B vectors, ymm2/3 A broadcasts, initialized with vxorpd+vmovapd instead of vzeroall / Lower vector.contract into a chain of outer products unrolled along K -> vector FMAs (register accumulator matrix) / MRxNR microkernel (outer-product lane FMA) that fills nearly the whole vector register file with accumulators / NEON mmt4d microkernel — up to 16 float32x4 accumulators (M0≤8 × N0=8), lhs lane-broadcast FMA via vfmaq_lane_f32, fully unrolled / Switch on remaining m,n as (min(m,5)<<4)|min(n,5) to recursively select tiles such as gemm<5,5>, <2,2>, <4,3> (separate tables for 32 vs 16 vector registers), inner loop uses #pragma GCC unroll 100 / kernel_rows x (kernel_cols/simd) accumulators fully unrolled by a comptime loop - A loaded as per-row vectors and FMA'd by lane index, B loaded at simd width from the packed buffer / micro_size_x x micro_size_y register tile per GPU thread (cache_write "local") + inner-loop vectorization and explicit unrolling

## Cases

### [Mozilla-Ocho/llamafile](../../analyses/Mozilla-Ocho__llamafile.md)

- Evidence: [llamafile/tinyblas_cpu.h · tinyBLAS::mnpack (VECTOR_REGISTERS == 32)](https://github.com/Mozilla-Ocho/llamafile/blob/389ca81d4bdd5bfe0f2be86dfae3a05cb7606cff/llamafile/tinyblas_cpu.h)
- Use in training: Cover the tail region with small tile templates to eliminate scalar tail loops
- Pitfalls: Separate tables for 32/16 registers so RM×RN accumulators plus loads do not exceed the register count

```
switch ((MIN(m - m0, 5) << 4) | MIN(n - n0, 5)) {
case 0x55: mc = 5; nc = 5; gemm<5, 5>(m0, m, n0, n); break;
case 0x54: ... case 0x22: mc = 2; nc = 2; gemm<2, 2>(m0, m, n0, n); break;
```

### [NVIDIA/warp](../../analyses/NVIDIA__warp.md)

- Evidence: [warp/native/tile_matmul.h · partitioned_gemm::scalar_matmul](https://github.com/NVIDIA/warp/blob/b23ce6a75ef9bd67f3aa95f1c259fbcc3e3ccfd8/warp/native/tile_matmul.h)
- Effect: claim: Faster than cuBLASDx (libmathdx) for small tiles and some shapes/dtypes - no LTO cost or launch-preparation cost; source: warp/native/tile_matmul.h; conditions: Crossover is shape/dtype dependent, docs say to benchmark directly
- Use in training: When running a small MLP or policy network inside a sim kernel, use a register-blocked GEMM instead of a tensor-core library
- Pitfalls: Fully unrolling a large K causes I-cache pressure - K>32 is left to the compiler
- Pitfalls: If M%BM==0 and N%BN==0, boundary checks are removed with if constexpr, otherwise a zero-fill branch

```
constexpr int BM = (blocks_8x4 >= min_blocks_75) ? 8 : (blocks_4x4 >= min_blocks_75) ? 4
                 : (blocks_4x2 >= min_blocks_75) ? 4 : (blocks_2x2 >= min_blocks_full) ? 2 : 1;
T sum[BM][BN];                      // accumulator = registers
if constexpr (K <= 32) { WP_PRAGMA_UNROLL for (k...) {...} }  // fully unroll only small K
sum[si][sj] = muladd<T>(a_reg[si], b_reg[sj], sum[si][sj]);
```

### [Tencent/ncnn](../../analyses/Tencent__ncnn.md)

- Evidence: [src/layer/arm/gemm_arm.cpp · gemm_transB_packed_tile](https://github.com/Tencent/ncnn/blob/e5cf8b5fc6eef88c1bd91959ca2d17f5fcc3bc8c/src/layer/arm/gemm_arm.cpp)
- Use in training: Use fixed-block microkernels instead of BLAS calls for CPU inference of small MLP policies and batched dynamics matmuls
- Pitfalls: Of 32 aarch64 v registers, 24 accumulators + 2 A + 3 B = 29 - growing it spills
- Pitfalls: armv7 (16 q registers) cannot fit the same block, so a separate small block (#elif __ARM_NEON) is needed

```
for (; jj + 11 < max_jj; jj += 12)      // 8(M) x 12(N) block, 24 q-register accumulators
  float32x4_t _pA0 = vld1q_f32(pA);  _pA1 = vld1q_f32(pA + 4);
  float32x4_t _pB0 = vld1q_f32(pB); _pB1 = ...(pB + 4); _pB2 = ...(pB + 8);
  _sum00 = vfmaq_laneq_f32(_sum00, _pA0, _pB0, 0);
  _sum01 = vfmaq_laneq_f32(_sum01, _pA1, _pB0, 0);
  ... (k hand-unrolled 4 times)
```

### [alibaba/MNN](../../analyses/alibaba__MNN.md)

- Evidence: [source/backend/cpu/arm/arm64/MNNPackedMatMul.S · MNNPackedMatMul](https://github.com/alibaba/MNN/blob/052fca7c26dc63138d83aabf77a94a99e4f4f4ae/source/backend/cpu/arm/arm64/MNNPackedMatMul.S)
- Use in training: For CPU policy inference GEMM, a fixed block using the whole register file for accumulation + fmul on the first iteration
- Pitfalls: d8-d15 are callee-saved, so they must be saved with stp in the prologue

```
// v0, v1, v2: A   v3, v4: B   v8 - v31: C
ld1 {v3.4s, v4.4s}, [x2], #32
ld1 {v0.4s, v1.4s, v2.4s}, [x15], #48
fmul v8.4s, v3.4s, v0.s[0]      // first iteration uses fmul -> no accumulator zero init needed
...
LoopL2:  fmla v8.4s, v3.4s, v0.s[0]  // k unrolled 2x
```

### [apache/tvm](../../analyses/apache__tvm.md)

- Evidence: [python/tvm/s_tir/dlight/gpu/matmul.py · Matmul.Config / Matmul.apply](https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/python/tvm/s_tir/dlight/gpu/matmul.py)
- Use in training: When hand-writing small fp32 GEMMs (policy nets) without tensor cores, a 4x4 register tile per thread is the default starting point
- Pitfalls: pad_einsum pads M/N/K to kernel tile multiples; removes boundary branches at the cost of wasted compute

```
by, vy, ty, yi = sch.split(y, [None, config.vthread_y, config.block_size_y, config.micro_size_y])
bx, vx, tx, xi = sch.split(x, [None, config.vthread_x, config.block_size_x, config.micro_size_x])
ko, ki = sch.split(k, factors=[None, config.micro_size_k])
sch.annotate(tx, ann_key="tirx.auto_unroll_max_step", ann_val=config.unroll)
l2g = sch.cache_write(main_block, 0, "local")
```

### [flame/blis](../../analyses/flame__blis.md)

- Evidence: [kernels/haswell/3/bli_gemm_haswell_asm_d6x8.c · bli_dgemm_haswell_asm_6x8](https://github.com/flame/blis/blob/190611518155446aea76e7306c98c999a1a5cfdd/kernels/haswell/3/bli_gemm_haswell_asm_d6x8.c)
- Use in training: Pick the tile so register budget = accumulators MR×(NR/width) + B vectors + A broadcasts ≤ register count
- Pitfalls: 12 of 16 registers for accumulation + 2 B + 2 A — using even one more spills
- Pitfalls: A -128 offset on addresses keeps displacements within 8-bit encoding range to shorten instructions

```
vxorpd( ymm4, ymm4, ymm4)  // vzeroall is expensive
vbroadcastsd(mem(rax, 0*8-128), ymm2)
vbroadcastsd(mem(rax, 1*8-128), ymm3)
vfmadd231pd(ymm0, ymm2, ymm4)
vfmadd231pd(ymm1, ymm2, ymm5)
vfmadd231pd(ymm0, ymm3, ymm6)
vfmadd231pd(ymm1, ymm3, ymm7)
```

### [flame/how-to-optimize-gemm](../../analyses/flame__how-to-optimize-gemm.md)

- Evidence: [src/MMult_4x4_15.c · AddDot4x4](https://github.com/flame/how-to-optimize-gemm/blob/40b1ec685db23e63ed92f3f60b0fef4cd193455d/src/MMult_4x4_15.c)
- Use in training: Template for the experiment order when hand-writing CPU kernels (register blocking → vectorization → blocking → packing)
- Pitfalls: Tutorial code has no tail handling (assumes sizes are multiples of 4)

```
c_00_c_10_vreg.v = _mm_setzero_pd();
...
a_0p_a_1p_vreg.v = _mm_load_pd( (double *) a );
```

### [iree-org/iree](../../analyses/iree-org__iree.md)

- Evidence: [runtime/src/iree/builtins/ukernel/arch/arm_64/mmt4d_arm_64_base.c · iree_uk_mmt4d_tile_f32f32f32_1x8x1_to_8x8x1_arm_64](https://github.com/iree-org/iree/blob/d7527a5cff72bee3e268349bf6a2d6a28a01e428/runtime/src/iree/builtins/ukernel/arch/arm_64/mmt4d_arm_64_base.c)
- Use in training: Use 8×8 accumulation + lane FMA as the base form when hand-writing ARM (Mac·Jetson·Pi) CPU policy inference
- Pitfalls: M0 only powers of two in 1–8 — of 32 NEON registers, 16 accumulators + 2 rhs + 2 lhs
- Pitfalls: Separate files for bf16·i8mm·dotprod·fp16fml branch kernels per CPU feature

```
float32x4_t acc[16];
acc[0] = vfmaq_lane_f32(acc[0], rhs[0], vget_low_f32(lhs[0]), 0);
acc[1] = vfmaq_lane_f32(acc[1], rhs[1], vget_low_f32(lhs[0]), 0);
acc[2] = vfmaq_lane_f32(acc[2], rhs[0], vget_low_f32(lhs[0]), 1);
acc[3] = vfmaq_lane_f32(acc[3], rhs[1], vget_low_f32(lhs[0]), 1);
```

### [libeigen/eigen](../../analyses/libeigen__eigen.md)

- Evidence: [Eigen/src/Core/products/GeneralBlockPanelKernel.h · EIGEN_GEBP_DO_STEP / gebp_use_double_accum](https://github.com/libeigen/eigen/blob/4ac692e5408be98af64a5944f2ef45ad60d421f3/Eigen/src/Core/products/GeneralBlockPanelKernel.h)
- Use in training: Split the FMA latency chain into two in small matmul hot loops
- Pitfalls: Double accumulators only when registers are spare (gebp_use_double_accum condition)

```
auto* odd_acc = use_double_accum ? D : C;
EIGEN_GEBP_DO_STEP(0, C);
EIGEN_GEBP_DO_STEP(1, odd_acc);
EIGEN_GEBP_DO_STEP(2, C);
EIGEN_GEBP_DO_STEP(3, odd_acc);
```

### [llvm/llvm-project](../../analyses/llvm__llvm-project.md)

- Evidence: [mlir/lib/Dialect/Vector/Transforms/LowerVectorContract.cpp · ContractionOpToOuterProductOpLowering / UnrolledOuterProductGenerator](https://github.com/llvm/llvm-project/blob/8368520b5b593d7da8c08a5d73d66d7e53c3c576/mlir/lib/Dialect/Vector/Transforms/LowerVectorContract.cpp)
- Use in training: Reference for hand-writing intrinsics in the standard CPU SIMD microkernel form (A column x B row outer-product accumulation)
- Pitfalls: Lowering strategy (OuterProduct/Dot/Matmul intrinsic) must match the target — a wrong choice explodes shuffles and extracts

```
///    %c0 = vector.outerproduct %atRow0, %bRow0, %c
///    ...
///    %cK = vector.outerproduct %atRowK, %bRowK, %cK-1
Value fma = vector::FMAOp::create(rewriter, loc, x, y, acc);
```

### [microsoft/onnxruntime](../../analyses/microsoft__onnxruntime.md)

- Evidence: [onnxruntime/core/mlas/lib/aarch64/SgemmKernelNeon.S · MultiplyAccumulateRow / MultiplyAccumulateBlock / LoadMatrixAElementsBy4](https://github.com/microsoft/onnxruntime/blob/f10bb94f27576067e79483470d63ffd8eaabc1df/onnxruntime/core/mlas/lib/aarch64/SgemmKernelNeon.S)
- Use in training: ARM CPU inference kernels use by-element FMA so no separate A-broadcast instruction is needed
- Pitfalls: Variants per row count (1/2/4) are generated by macros - boundary rows use the smaller variants

```
fmla    v\Vec1Reg\().4s,v4.4s,\MatrixAReg\().s[\Broadcast\()]
fmla    v\Vec2Reg\().4s,v5.4s,\MatrixAReg\().s[\Broadcast\()]
fmla    v\Vec3Reg\().4s,v6.4s,\MatrixAReg\().s[\Broadcast\()]
fmla    v\Vec4Reg\().4s,v7.4s,\MatrixAReg\().s[\Broadcast\()]
```

### [modular/modular](../../analyses/modular__modular.md)

- Evidence: [max/kernels/src/linalg/matmul/cpu/neon.mojo · Inner_matmul_neon._accumulate_lane](https://github.com/modular/modular/blob/f15175c6a84bc36b2b1946131084757be87c7980/max/kernels/src/linalg/matmul/cpu/neon.mojo)
- Use in training: Even in high-level languages (Mojo, C++ templates), build the same register blocks as intrinsics through compile-time unrolling
- Pitfalls: kernel_rows/cols must be compile-time constants to stay in registers - runtime values spill to the stack

```
comptime for lane in range(a_col_size):
    comptime for col in range(kernel_cols // simd_size):
        var b_val = (b_ptr.unsafe_offset(col * simd_size)).unsafe_load[width=simd_size]()
        comptime for row in range(kernel_rows):
            c_val = fma[dtype=c_local.dtype, width=simd_size](a_val[lane], b_val, c_val)
    b_ptr = b_ptr.unsafe_offset(kernel_cols)
```

### [pytorch/pytorch](../../analyses/pytorch__pytorch.md)

- Evidence: [torch/_inductor/codegen/cpp_micro_gemm.py · CppMicroGemmFP32Vec / CppMicroGemmAMX / CppMicroGemmAVX512VNNI](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/codegen/cpp_micro_gemm.py)
- Use in training: Compile small MLP inference of CPU rollout workers with the max-autotune CPU template or write it directly with the same register-block rule
- Pitfalls: AVX2 register-block candidates (4,24),(4,16),(8,8) - accumulators+B+A must fit within 16 ymm
- Pitfalls: AMX forces N%block_n==0 and K%2==0 (VNNI packing)

```
constexpr auto VLEN = Vectorized::size();
constexpr auto ROWS = BLOCK_M;
constexpr auto COLS = BLOCK_N / VLEN;
Vectorized va;
at::vec::VectorizedN<{{compute_t}}, COLS> vb;
at::vec::VectorizedN<{{compute_t}}, ROWS*COLS> vc;
_mm_prefetch(B + (k + {{block_k}}) * ldb + col * VLEN, _MM_HINT_T0);
```

### [salykova/matmul.c](../../analyses/salykova__matmul.c.md)

- Evidence: [https://www.agner.org/optimize/ · instruction_tables.pdf / microarchitecture.pdf - FMA latency and throughput, port count (basis for the accumulator count)](https://www.agner.org/optimize/), [src/kernel.c · fma_loop_00..05 / kernel_16x6_load_accum](https://github.com/salykova/matmul.c/blob/bde9cb75edb1f74d9ee297abfeae605c0b9416fa/src/kernel.c)
- Use in training: Make hot GEMMs of small policy networks and sim linear algebra on the CPU register-resident outer products
- Pitfalls: Of 16 ymm, 12 accumulators + 2 A + 1 B = 15 - using one more spills
- Pitfalls: 12 accumulators = 12 independent FMA chains -> FMA latency (4) x throughput (2/cycle) = 8 or more, so the pipe saturates (inferred - based on Agner Fog tables)
- Pitfalls: Built with -mno-avx512f (tutorial) - with AVX-512, redesign the kernel shape

```
*a0_packFloat8 = _mm256_loadu_ps(blockA_packed);
*a1_packFloat8 = _mm256_loadu_ps(blockA_packed + 8);
*b_packFloat8 = _mm256_broadcast_ss(blockB_packed);
*C_accum_00 = _mm256_fmadd_ps(*a0_packFloat8, *b_packFloat8, *C_accum_00);
*C_accum_01 = _mm256_fmadd_ps(*a1_packFloat8, *b_packFloat8, *C_accum_01);
blockA_packed += 16; blockB_packed += 6;
```

### [uxlfoundation/oneDNN](../../analyses/uxlfoundation__oneDNN.md)

- Evidence: [src/cpu/x64/brgemm/jit_brgemm_kernel.cpp · accm / bcst / load / max_effective_vregs](https://github.com/uxlfoundation/oneDNN/blob/524046ff905374b6403985c0b0d868b08f07587d/src/cpu/x64/brgemm/jit_brgemm_kernel.cpp)
- Use in training: Compute the register budget table (accumulators + broadcast + load + post-op temporaries) first and then decide the tile
- Pitfalls: If post-ops, f4 decompression and so on take registers (used_vregs), the accumulator tile shrinks
- Pitfalls: A comment records a bug where indexing by ldb goes beyond zmm31 at ld_block2 >= 6

```
Vmm accm(int ld_block, int bd, int ld) const noexcept {
    return Vmm(max_effective_vregs - 1 - (bd * ld_block + ld));
}
int idx = max_effective_vregs - 1 - (brg.ld_block2 * brg.bd_block) - bd;  // bcst
```

