# With fast_mode and bf16 support convert fp32 inputs to bf16 for BFMMLA kernels (interleaved_bf16fp32_mmla_8x12) (`matrix-extension-outer-product`)

- Category: `tensor-cores`
- Bottleneck: `compute-bound`, `instruction-throughput`, `tensor-core-underuse`
- Repositories: 4

Also known as: Choose between the AMX tile (tileloadd/tdpbf16ps) and AVX-512 VNNI/bf16 (vdpbf16ps) paths in the same BRGeMM generator / SME2 variant - 1VL x 4VL output tiles accumulated in the ZA array via mopa (outer-product accumulate), streaming mode / With fast_mode and bf16 support, convert fp32 inputs to bf16 for BFMMLA kernels (interleaved_bf16fp32_mmla_8x12, hybrid_fp32bf16fp32_mmla), SME2 gemv path / bf16 GEMM with SVE BFMMLA (2x4 by 4x2 block matrix-multiply instruction); the SME2 version does ZA tile outer-product accumulation

## Cases

### [ARM-software/ComputeLibrary](../../analyses/ARM-software__ComputeLibrary.md)

- Evidence: [src/core/NEON/kernels/arm_gemm/gemm_fp32.cpp · args._fast_mode && args._ci->has_bf16()](https://github.com/ARM-software/ComputeLibrary/blob/aa3b40f2d77f9c2cc3a395ecd958ce726be906d4/src/core/NEON/kernels/arm_gemm/gemm_fp32.cpp)
- Use in training: For Arm CPU inference, fp32 -> bf16 MMLA when accuracy allows
- Pitfalls: fast_mode turns fp32 results into bf16 precision - result-changing optimization
- Pitfalls: check accuracy

### [ARM-software/kleidiai](../../analyses/ARM-software__kleidiai.md)

- Evidence: [kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4cxp/kai_matmul_clamp_f32_qai8dxp1vlx8_qsi4cxp4vlx8_1vlx4vl_sme2_mopa.c · sme2_mopa variant](https://github.com/ARM-software/kleidiai/blob/22b017192033ee1d2189935b01c678fa3d7faa4d/kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4cxp/kai_matmul_clamp_f32_qai8dxp1vlx8_qsi4cxp4vlx8_1vlx4vl_sme2_mopa.c)
- Use in training: Prefill GEMM on SME2-capable Arm cores (Apple M4 etc.)
- Pitfalls: README: SME kernels cannot be used inside a call chain that already uses ZA (needs compiler SME ABI support)

### [OpenMathLib/OpenBLAS](../../analyses/OpenMathLib__OpenBLAS.md)

- Evidence: [kernel/arm64/sbgemm_kernel_8x4_neoversen2_impl.c · MATMUL(M, N) svbfmmla](https://github.com/OpenMathLib/OpenBLAS/blob/603885ed3864ac951764dc752924fe206e21f274/kernel/arm64/sbgemm_kernel_8x4_neoversen2_impl.c), [kernel/arm64/sbgemm_kernel_sme2.c · SME2 sbgemm](https://github.com/OpenMathLib/OpenBLAS/blob/603885ed3864ac951764dc752924fe206e21f274/kernel/arm64/sbgemm_kernel_sme2.c)
- Use in training: bf16 GEMM for CPU training and inference on Arm servers (Neoverse V1/N2, Graviton 3/4)
- Pitfalls: MMLA results are in a 2x2 block layout so they must be rearranged before storing and the packing format is dedicated (sbgemm_ncopy_*)

```
#define MATMUL(M, N) mc##M##N = svbfmmla(mc##M##N, ma##M, mb##N);
```

### [uxlfoundation/oneDNN](../../analyses/uxlfoundation__oneDNN.md)

- Evidence: [src/cpu/x64/brgemm/jit_brgemm_kernel.cpp · maybe_tileloadd_nt / vdpbf16ps](https://github.com/uxlfoundation/oneDNN/blob/524046ff905374b6403985c0b0d868b08f07587d/src/cpu/x64/brgemm/jit_brgemm_kernel.cpp)
- Use in training: bf16 CPU training and inference on Sapphire Rapids or newer

