# 스레드마다 BM×BN 출력 부분 타일을 레지스터에 두고 K 를 따라 외적 누적, 부분 타일 크기를 활용률 75%·연산 강도로 컴파일 시 선택 (`register-blocked-microkernel`)

- 분류: `simd-intrinsics`
- 병목: `cache-miss`, `compute-bound`, `instruction-throughput`, `latency-bound`, `low-occupancy`, `memory-bandwidth`, `register-pressure`
- 사용 저장소: 15개

다른 이름: 12x8 FP32 GEMM 손 어셈블리(v8~v31 24개 누산, 첫 k는 fmul로 0 초기화 생략) / 16x6 FMA 마이크로커널 — A 2벡터 적재 x B 6스칼라 브로드캐스트 = 누산기 ymm 12개 레지스터 상주 / AArch64 어셈블리 SGEMM — 행마다 fmla v.4s, vB, vA.s[lane] 4개(16열)로 누산, A 는 4개씩 적재해 레인 브로드캐스트 / BRGeMM 누산기 배정 — accm(ld_block, bd, ld) = 최대 유효 레지스터 - 1 - (bd*ld_block + ld), 브로드캐스트·로드 레지스터는 그 아래, 남은 수로 bd_block×ld_block2 결정 / C 의 4×4 블록을 SSE2 __m128d 레지스터 8개에 누적, A 는 _mm_load_pd 2원소, B 는 loaddup 브로드캐스트 / CPU GEMM 마이크로커널 — A 원소 브로드캐스트 × B 벡터, ROWS×COLS 벡터 누산기(AVX2/AVX512/AMX/VNNI 템플릿) / GEBP 마이크로 스텝 — MrPackets×NrCols 누산기 배열에 packet FMA, k 를 8 단계 펼치고 짝/홀 단계를 두 누산기 세트(C/D) 에 번갈아 누적 / GPU 스레드당 micro_size_x×micro_size_y 레지스터 타일(cache_write "local") + 안쪽 루프 벡터화·명시 언롤 / Haswell d6x8 — ymm4~15 12개 누산기(6행×2벡터), ymm0/1 은 B 2벡터, ymm2/3 은 A 브로드캐스트, vzeroall 대신 vxorpd+vmovapd 로 초기화 / NEON mmt4d 마이크로커널 — float32x4 누산기 최대 16개(M0≤8 × N0=8), vfmaq_lane_f32 로 lhs 레인 브로드캐스트 FMA, 완전 언롤 / comptime 루프로 완전 언롤된 kernel_rows × (kernel_cols/simd) 누산기 — A 는 행별 벡터 적재 후 레인 인덱스로 FMA, B 는 포장 버퍼에서 simd 폭 적재 / vector.contract 를 K 방향으로 펼친 외적(outerproduct) 연쇄 → 벡터 FMA 로 하강(레지스터 누산 행렬) / 남은 m,n 을 (min(m,5)<<4)|min(n,5) 로 switch 해 gemm<5,5>·<2,2>·<4,3> 등 타일을 재귀 선택(벡터 레지스터 32개 vs 16개 표 분리), 안쪽 루프는 #pragma GCC unroll 100 / 누산기로 벡터 레지스터 파일을 거의 다 채우는 MRxNR 마이크로커널(외적형 lane FMA) / 스레드마다 BM×BN 출력 부분 타일을 레지스터에 두고 K 를 따라 외적 누적, 부분 타일 크기를 활용률 75%·연산 강도로 컴파일 시 선택

## 사례

### [Mozilla-Ocho/llamafile](../../analyses/Mozilla-Ocho__llamafile.md)

- 근거: [llamafile/tinyblas_cpu.h · tinyBLAS::mnpack (VECTOR_REGISTERS == 32)](https://github.com/Mozilla-Ocho/llamafile/blob/389ca81d4bdd5bfe0f2be86dfae3a05cb7606cff/llamafile/tinyblas_cpu.h)
- 학습에 쓰는 법: 꼬리 영역을 작은 타일 템플릿으로 덮어 스칼라 꼬리 루프 제거
- 함정: RM×RN 누산기 + 로드가 레지스터 수를 넘지 않게 레지스터 32/16 별 표

```
switch ((MIN(m - m0, 5) << 4) | MIN(n - n0, 5)) {
case 0x55: mc = 5; nc = 5; gemm<5, 5>(m0, m, n0, n); break;
case 0x54: ... case 0x22: mc = 2; nc = 2; gemm<2, 2>(m0, m, n0, n); break;
```

### [NVIDIA/warp](../../analyses/NVIDIA__warp.md)

- 근거: [warp/native/tile_matmul.h · partitioned_gemm::scalar_matmul](https://github.com/NVIDIA/warp/blob/b23ce6a75ef9bd67f3aa95f1c259fbcc3e3ccfd8/warp/native/tile_matmul.h)
- 효과: claim: 작은 타일·일부 shape/dtype에서 cuBLASDx(libmathdx)보다 빠름 — LTO 비용과 launch 준비 비용이 없어서; source: warp/native/tile_matmul.h; conditions: 교차점은 shape·dtype 의존, 직접 벤치하라고 명시
- 학습에 쓰는 법: 작은 MLP·정책망을 시뮬 커널 안에서 돌릴 때 텐서코어 라이브러리 대신 레지스터 블록 GEMM
- 함정: 큰 K 를 완전 언롤하면 I-cache 압박 — K>32 는 컴파일러에 맡김
- 함정: M%BM==0, N%BN==0 이면 경계 검사를 if constexpr 로 제거, 아니면 0 채움 분기

```
constexpr int BM = (blocks_8x4 >= min_blocks_75) ? 8 : (blocks_4x4 >= min_blocks_75) ? 4
                 : (blocks_4x2 >= min_blocks_75) ? 4 : (blocks_2x2 >= min_blocks_full) ? 2 : 1;
T sum[BM][BN];                      // 누산기 = 레지스터
if constexpr (K <= 32) { WP_PRAGMA_UNROLL for (k...) {...} }  // 작은 K만 완전 언롤
sum[si][sj] = muladd<T>(a_reg[si], b_reg[sj], sum[si][sj]);
```

### [Tencent/ncnn](../../analyses/Tencent__ncnn.md)

- 근거: [src/layer/arm/gemm_arm.cpp · gemm_transB_packed_tile](https://github.com/Tencent/ncnn/blob/e5cf8b5fc6eef88c1bd91959ca2d17f5fcc3bc8c/src/layer/arm/gemm_arm.cpp)
- 학습에 쓰는 법: 작은 MLP 정책 CPU 추론·배치 동역학 행렬곱을 BLAS 호출 대신 고정 블록 마이크로커널로
- 함정: aarch64 v레지스터 32개 중 누산 24 + A 2 + B 3 = 29 — 더 키우면 스필
- 함정: armv7(q레지스터 16개)은 같은 블록이 안 들어가 별도 작은 블록(#elif __ARM_NEON) 필요

```
for (; jj + 11 < max_jj; jj += 12)      // 8(M) x 12(N) 블록, 누산기 24개 q레지스터
  float32x4_t _pA0 = vld1q_f32(pA);  _pA1 = vld1q_f32(pA + 4);
  float32x4_t _pB0 = vld1q_f32(pB); _pB1 = ...(pB + 4); _pB2 = ...(pB + 8);
  _sum00 = vfmaq_laneq_f32(_sum00, _pA0, _pB0, 0);
  _sum01 = vfmaq_laneq_f32(_sum01, _pA1, _pB0, 0);
  ... (k 4회 손 언롤)
```

### [alibaba/MNN](../../analyses/alibaba__MNN.md)

- 근거: [source/backend/cpu/arm/arm64/MNNPackedMatMul.S · MNNPackedMatMul](https://github.com/alibaba/MNN/blob/052fca7c26dc63138d83aabf77a94a99e4f4f4ae/source/backend/cpu/arm/arm64/MNNPackedMatMul.S)
- 학습에 쓰는 법: CPU 정책 추론 GEMM은 레지스터 파일 전부를 누산에 쓰는 고정 블록 + 첫 반복 fmul
- 함정: d8~d15는 callee-saved라 프롤로그에서 stp로 저장해야 함

```
// v0, v1, v2: A   v3, v4: B   v8 - v31: C
ld1 {v3.4s, v4.4s}, [x2], #32
ld1 {v0.4s, v1.4s, v2.4s}, [x15], #48
fmul v8.4s, v3.4s, v0.s[0]      // 첫 반복은 fmul -> 누산기 0 초기화 불필요
...
LoopL2:  fmla v8.4s, v3.4s, v0.s[0]  // k 2회 언롤
```

### [apache/tvm](../../analyses/apache__tvm.md)

- 근거: [python/tvm/s_tir/dlight/gpu/matmul.py · Matmul.Config / Matmul.apply](https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/python/tvm/s_tir/dlight/gpu/matmul.py)
- 학습에 쓰는 법: 텐서코어를 못 쓰는 fp32 소형 GEMM(정책망) 직접 작성 시 스레드당 4×4 레지스터 타일이 기본 출발점
- 함정: pad_einsum 으로 M/N/K 를 커널 타일 배수로 패딩 — 경계 분기 제거 대신 계산 낭비

```
by, vy, ty, yi = sch.split(y, [None, config.vthread_y, config.block_size_y, config.micro_size_y])
bx, vx, tx, xi = sch.split(x, [None, config.vthread_x, config.block_size_x, config.micro_size_x])
ko, ki = sch.split(k, factors=[None, config.micro_size_k])
sch.annotate(tx, ann_key="tirx.auto_unroll_max_step", ann_val=config.unroll)
l2g = sch.cache_write(main_block, 0, "local")
```

### [flame/blis](../../analyses/flame__blis.md)

- 근거: [kernels/haswell/3/bli_gemm_haswell_asm_d6x8.c · bli_dgemm_haswell_asm_6x8](https://github.com/flame/blis/blob/190611518155446aea76e7306c98c999a1a5cfdd/kernels/haswell/3/bli_gemm_haswell_asm_d6x8.c)
- 학습에 쓰는 법: 레지스터 예산 = 누산기 MR×(NR/폭) + B 벡터 + A 브로드캐스트 ≤ 레지스터 수 로 타일을 정함
- 함정: 레지스터 16개 중 12개 누산 + 2 B + 2 A — 한 개라도 더 쓰면 spill
- 함정: 주소에 -128 오프셋을 두어 8비트 변위 인코딩 범위 안에서 명령 길이 단축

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

- 근거: [src/MMult_4x4_15.c · AddDot4x4](https://github.com/flame/how-to-optimize-gemm/blob/40b1ec685db23e63ed92f3f60b0fef4cd193455d/src/MMult_4x4_15.c)
- 학습에 쓰는 법: 직접 CPU 커널을 짤 때 단계별 실험 순서(레지스터 블록 → 벡터화 → 블록 → 패킹) 의 표본
- 함정: 교재 코드라 꼬리 처리 없음(크기가 4 배수 가정)

```
c_00_c_10_vreg.v = _mm_setzero_pd();
...
a_0p_a_1p_vreg.v = _mm_load_pd( (double *) a );
```

### [iree-org/iree](../../analyses/iree-org__iree.md)

- 근거: [runtime/src/iree/builtins/ukernel/arch/arm_64/mmt4d_arm_64_base.c · iree_uk_mmt4d_tile_f32f32f32_1x8x1_to_8x8x1_arm_64](https://github.com/iree-org/iree/blob/d7527a5cff72bee3e268349bf6a2d6a28a01e428/runtime/src/iree/builtins/ukernel/arch/arm_64/mmt4d_arm_64_base.c)
- 학습에 쓰는 법: ARM(맥·젯슨·Pi) CPU 정책 추론을 직접 짤 때 8×8 누산 + lane FMA 를 기본 형태로
- 함정: M0 는 1~8 의 2의 거듭제곱만 — 32개 NEON 레지스터 중 누산 16 + rhs 2 + lhs 2
- 함정: bf16·i8mm·dotprod·fp16fml 별 파일로 CPU 기능마다 다른 커널 분기

```
float32x4_t acc[16];
acc[0] = vfmaq_lane_f32(acc[0], rhs[0], vget_low_f32(lhs[0]), 0);
acc[1] = vfmaq_lane_f32(acc[1], rhs[1], vget_low_f32(lhs[0]), 0);
acc[2] = vfmaq_lane_f32(acc[2], rhs[0], vget_low_f32(lhs[0]), 1);
acc[3] = vfmaq_lane_f32(acc[3], rhs[1], vget_low_f32(lhs[0]), 1);
```

### [libeigen/eigen](../../analyses/libeigen__eigen.md)

- 근거: [Eigen/src/Core/products/GeneralBlockPanelKernel.h · EIGEN_GEBP_DO_STEP / gebp_use_double_accum](https://github.com/libeigen/eigen/blob/4ac692e5408be98af64a5944f2ef45ad60d421f3/Eigen/src/Core/products/GeneralBlockPanelKernel.h)
- 학습에 쓰는 법: 작은 행렬 곱 핫루프에서 FMA 지연 사슬을 두 갈래로 나눔
- 함정: 이중 누산기는 레지스터가 남을 때만(gebp_use_double_accum 조건)

```
auto* odd_acc = use_double_accum ? D : C;
EIGEN_GEBP_DO_STEP(0, C);
EIGEN_GEBP_DO_STEP(1, odd_acc);
EIGEN_GEBP_DO_STEP(2, C);
EIGEN_GEBP_DO_STEP(3, odd_acc);
```

### [llvm/llvm-project](../../analyses/llvm__llvm-project.md)

- 근거: [mlir/lib/Dialect/Vector/Transforms/LowerVectorContract.cpp · ContractionOpToOuterProductOpLowering / UnrolledOuterProductGenerator](https://github.com/llvm/llvm-project/blob/8368520b5b593d7da8c08a5d73d66d7e53c3c576/mlir/lib/Dialect/Vector/Transforms/LowerVectorContract.cpp)
- 학습에 쓰는 법: CPU SIMD 마이크로커널의 표준 형태(A 열 × B 행 외적 누산)로 직접 intrinsics 작성 시 기준
- 함정: 하강 전략(OuterProduct/Dot/Matmul intrinsic)을 타깃에 맞게 골라야 함 — 잘못 고르면 셔플·추출이 폭증

```
///    %c0 = vector.outerproduct %atRow0, %bRow0, %c
///    ...
///    %cK = vector.outerproduct %atRowK, %bRowK, %cK-1
Value fma = vector::FMAOp::create(rewriter, loc, x, y, acc);
```

### [microsoft/onnxruntime](../../analyses/microsoft__onnxruntime.md)

- 근거: [onnxruntime/core/mlas/lib/aarch64/SgemmKernelNeon.S · MultiplyAccumulateRow / MultiplyAccumulateBlock / LoadMatrixAElementsBy4](https://github.com/microsoft/onnxruntime/blob/f10bb94f27576067e79483470d63ffd8eaabc1df/onnxruntime/core/mlas/lib/aarch64/SgemmKernelNeon.S)
- 학습에 쓰는 법: ARM CPU 추론 커널은 by-element FMA 로 A 브로드캐스트 명령을 따로 쓰지 않는다
- 함정: 매크로로 행 수(1/2/4)별 변형을 생성 — 경계 행은 작은 변형으로

```
fmla    v\Vec1Reg\().4s,v4.4s,\MatrixAReg\().s[\Broadcast\()]
fmla    v\Vec2Reg\().4s,v5.4s,\MatrixAReg\().s[\Broadcast\()]
fmla    v\Vec3Reg\().4s,v6.4s,\MatrixAReg\().s[\Broadcast\()]
fmla    v\Vec4Reg\().4s,v7.4s,\MatrixAReg\().s[\Broadcast\()]
```

### [modular/modular](../../analyses/modular__modular.md)

- 근거: [max/kernels/src/linalg/matmul/cpu/neon.mojo · Inner_matmul_neon._accumulate_lane](https://github.com/modular/modular/blob/f15175c6a84bc36b2b1946131084757be87c7980/max/kernels/src/linalg/matmul/cpu/neon.mojo)
- 학습에 쓰는 법: 고급 언어(Mojo·C++ 템플릿)에서도 compile-time 언롤로 intrinsics 와 같은 레지스터 블록을 만든다
- 함정: kernel_rows/cols 는 컴파일 상수여야 레지스터에 남음 — 런타임 값이면 스택으로 떨어짐

```
comptime for lane in range(a_col_size):
    comptime for col in range(kernel_cols // simd_size):
        var b_val = (b_ptr.unsafe_offset(col * simd_size)).unsafe_load[width=simd_size]()
        comptime for row in range(kernel_rows):
            c_val = fma[dtype=c_local.dtype, width=simd_size](a_val[lane], b_val, c_val)
    b_ptr = b_ptr.unsafe_offset(kernel_cols)
```

### [pytorch/pytorch](../../analyses/pytorch__pytorch.md)

- 근거: [torch/_inductor/codegen/cpp_micro_gemm.py · CppMicroGemmFP32Vec / CppMicroGemmAMX / CppMicroGemmAVX512VNNI](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/codegen/cpp_micro_gemm.py)
- 학습에 쓰는 법: CPU 롤아웃 워커의 작은 MLP 추론을 max-autotune CPU 템플릿으로 컴파일하거나 같은 레지스터 블록 규칙으로 직접 작성
- 함정: AVX2 레지스터 블록 후보 (4,24),(4,16),(8,8) — 16개 ymm 안에 누산기+B+A가 들어가야 함
- 함정: AMX는 N%block_n==0, K%2==0 강제(VNNI 패킹)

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

- 근거: [https://www.agner.org/optimize/ · instruction_tables.pdf / microarchitecture.pdf — FMA 지연·처리량, 포트 수(누산기 개수 근거)](https://github.com/salykova/matmul.c/blob/bde9cb75edb1f74d9ee297abfeae605c0b9416fa/https://www.agner.org/optimize/), [src/kernel.c · fma_loop_00..05 / kernel_16x6_load_accum](https://github.com/salykova/matmul.c/blob/bde9cb75edb1f74d9ee297abfeae605c0b9416fa/src/kernel.c)
- 학습에 쓰는 법: CPU에서 도는 작은 정책망·시뮬 선형대수의 핫 GEMM을 레지스터 상주 외적으로
- 함정: ymm 16개 중 누산 12 + A 2 + B 1 = 15 — 한 개 더 쓰면 스필
- 함정: 누산기 12개 = 독립 FMA 사슬 12개 → FMA 지연(4)x처리량(2/사이클)=8 이상이라 파이프 포화(추정: Agner Fog 표 기준)
- 함정: -mno-avx512f로 빌드(튜토리얼) — AVX-512면 커널 모양 다시 설계

```
*a0_packFloat8 = _mm256_loadu_ps(blockA_packed);
*a1_packFloat8 = _mm256_loadu_ps(blockA_packed + 8);
*b_packFloat8 = _mm256_broadcast_ss(blockB_packed);
*C_accum_00 = _mm256_fmadd_ps(*a0_packFloat8, *b_packFloat8, *C_accum_00);
*C_accum_01 = _mm256_fmadd_ps(*a1_packFloat8, *b_packFloat8, *C_accum_01);
blockA_packed += 16; blockB_packed += 6;
```

### [uxlfoundation/oneDNN](../../analyses/uxlfoundation__oneDNN.md)

- 근거: [src/cpu/x64/brgemm/jit_brgemm_kernel.cpp · accm / bcst / load / max_effective_vregs](https://github.com/uxlfoundation/oneDNN/blob/524046ff905374b6403985c0b0d868b08f07587d/src/cpu/x64/brgemm/jit_brgemm_kernel.cpp)
- 학습에 쓰는 법: 레지스터 예산표(누산 + 브로드캐스트 + 로드 + post-op 임시) 를 먼저 계산하고 타일을 정함
- 함정: post-op·f4 압축 해제 등이 레지스터를 빼앗으면(used_vregs) 누산기 타일이 줄어듦
- 함정: ldb 로 인덱싱하면 ld_block2 ≥ 6 에서 zmm31 을 넘는 버그를 주석에 기록

```
Vmm accm(int ld_block, int bd, int ld) const noexcept {
    return Vmm(max_effective_vregs - 1 - (bd * ld_block + ld));
}
int idx = max_effective_vregs - 1 - (brg.ld_block2 * brg.bd_block) - bd;  // bcst
```

