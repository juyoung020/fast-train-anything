# fast_mode 이고 bf16 지원이면 fp32 입력을 bf16 으로 바꿔 BFMMLA 커널(interleaved_bf16fp32_mmla_8x12, hybrid_fp32bf16fp32_mmla), SME2 gemv 경로 (`matrix-extension-outer-product`)

- 분류: `tensor-cores`
- 병목: `compute-bound`, `instruction-throughput`, `tensor-core-underuse`
- 사용 저장소: 4개

다른 이름: AMX 타일(tileloadd/tdpbf16ps) 과 AVX-512 VNNI/bf16(vdpbf16ps) 경로를 같은 BRGeMM 생성기에서 선택 / SME2 변형 — 1VL×4VL 출력 타일을 ZA 배열에 mopa(외적 누적), 스트리밍 모드 / bf16 GEMM 을 SVE BFMMLA(2×4·4×2 블록 행렬곱 명령) 로, SME2 판은 ZA 타일 외적 누적 / fast_mode 이고 bf16 지원이면 fp32 입력을 bf16 으로 바꿔 BFMMLA 커널(interleaved_bf16fp32_mmla_8x12, hybrid_fp32bf16fp32_mmla), SME2 gemv 경로

## 사례

### [ARM-software/ComputeLibrary](../../analyses/ARM-software__ComputeLibrary.md)

- 근거: [src/core/NEON/kernels/arm_gemm/gemm_fp32.cpp · args._fast_mode && args._ci->has_bf16()](https://github.com/ARM-software/ComputeLibrary/blob/aa3b40f2d77f9c2cc3a395ecd958ce726be906d4/src/core/NEON/kernels/arm_gemm/gemm_fp32.cpp)
- 학습에 쓰는 법: Arm CPU 추론에서 정확도 허용 시 fp32 → bf16 MMLA
- 함정: fast_mode 는 fp32 결과를 bf16 정밀도로 바꿈 — 결과 변경형 최적화이므로 정확도 확인

### [ARM-software/kleidiai](../../analyses/ARM-software__kleidiai.md)

- 근거: [kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4cxp/kai_matmul_clamp_f32_qai8dxp1vlx8_qsi4cxp4vlx8_1vlx4vl_sme2_mopa.c · sme2_mopa 변형](https://github.com/ARM-software/kleidiai/blob/22b017192033ee1d2189935b01c678fa3d7faa4d/kai/ukernels/matmul/matmul_clamp_f32_qai8dxp_qsi4cxp/kai_matmul_clamp_f32_qai8dxp1vlx8_qsi4cxp4vlx8_1vlx4vl_sme2_mopa.c)
- 학습에 쓰는 법: SME2 지원 Arm 코어(애플 M4 등) 의 프리필 GEMM
- 함정: README: SME 커널은 이미 ZA 를 쓰는 호출 사슬 안에서는 쓸 수 없음(컴파일러 SME ABI 지원 필요)

### [OpenMathLib/OpenBLAS](../../analyses/OpenMathLib__OpenBLAS.md)

- 근거: [kernel/arm64/sbgemm_kernel_8x4_neoversen2_impl.c · MATMUL(M, N) svbfmmla](https://github.com/OpenMathLib/OpenBLAS/blob/603885ed3864ac951764dc752924fe206e21f274/kernel/arm64/sbgemm_kernel_8x4_neoversen2_impl.c), [kernel/arm64/sbgemm_kernel_sme2.c · SME2 sbgemm](https://github.com/OpenMathLib/OpenBLAS/blob/603885ed3864ac951764dc752924fe206e21f274/kernel/arm64/sbgemm_kernel_sme2.c)
- 학습에 쓰는 법: Arm 서버(Neoverse V1/N2, 그래비톤3/4) CPU 학습·추론의 bf16 GEMM
- 함정: MMLA 결과는 2×2 블록 배치라 저장 전 재배열 필요
- 함정: 패킹 형식도 전용(sbgemm_ncopy_*)

```
#define MATMUL(M, N) mc##M##N = svbfmmla(mc##M##N, ma##M, mb##N);
```

### [uxlfoundation/oneDNN](../../analyses/uxlfoundation__oneDNN.md)

- 근거: [src/cpu/x64/brgemm/jit_brgemm_kernel.cpp · maybe_tileloadd_nt / vdpbf16ps](https://github.com/uxlfoundation/oneDNN/blob/524046ff905374b6403985c0b0d868b08f07587d/src/cpu/x64/brgemm/jit_brgemm_kernel.cpp)
- 학습에 쓰는 법: 사파이어래피즈 이상에서 bf16 CPU 학습·추론

