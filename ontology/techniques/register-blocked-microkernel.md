# 누산기로 벡터 레지스터 파일을 거의 다 채우는 MRxNR 마이크로커널(외적형 lane FMA) (`register-blocked-microkernel`)

- 분류: `simd-intrinsics`
- 병목: `cache-miss`, `compute-bound`, `instruction-throughput`, `memory-bandwidth`, `register-pressure`
- 사용 저장소: 3개 · 씨앗 목록에 없는 새 기법

다른 이름: 12x8 FP32 GEMM 손 어셈블리(v8~v31 24개 누산, 첫 k는 fmul로 0 초기화 생략) / CPU GEMM 마이크로커널 — A 원소 브로드캐스트 × B 벡터, ROWS×COLS 벡터 누산기(AVX2/AVX512/AMX/VNNI 템플릿) / 누산기로 벡터 레지스터 파일을 거의 다 채우는 MRxNR 마이크로커널(외적형 lane FMA)

## 사례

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

