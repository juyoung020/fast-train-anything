# Prefetch(_mm_prefetch T0 / __builtin_prefetch) 와 FlushCacheline·Pause 를 이식 가능 함수로 제공 (`software-prefetch-distance`)

- 분류: `memory-layout`
- 병목: `cache-miss`, `latency-bound`, `memory-bandwidth`
- 사용 저장소: 8개

다른 이름: Prefetch(_mm_prefetch T0 / __builtin_prefetch) 와 FlushCacheline·Pause 를 이식 가능 함수로 제공, matvec 에서는 '다음 1~3행 prefetch 이득 없음' 을 측정해 생략 / __pldx(읽기/쓰기, 캐시 단계 L1~SLC, KEEP/STRM) 명시 프리페치와 범위 프리페치 / brgattr.hint_prefetchw 로 출력 C/D 에 prefetchw(쓰기 의도) 삽입 / 다음 B 블록(B_pf) 과 임베딩 다음 인덱스 행을 prefetcht0 로 — 임베딩은 prefetch 거리를 커널 생성 인자로 / 메인 루프 진입 전 A 각 행과 B 를 PRFM PLDL1KEEP 로 64바이트 간격 prefetch / 생성기 설정의 a/b prefetch 제어(ace_a_prefetch_ctrl 등) 로 다음 블록 prefetch 를 커널에 삽입 / 패킹 루프에서 다음 8행의 두 캐시라인을 prfm pldl1keep으로 미리 당김 / 패킹된 blA/blB 를 고정 거리(+48, +16*LhsProgress) 앞서 prefetch, Arm/MIPS 에서만 rhs prefetch 추가

## 사례

### [ARM-software/acle](../../analyses/ARM-software__acle.md)

- 근거: [main/acle.md · Memory prefetch intrinsics: __pld / __pldx / __pldx_range](https://github.com/ARM-software/acle/blob/6060ef0ad493b55d028ef1ccb8054dbdb6c9e6b6/main/acle.md)
- 학습에 쓰는 법: CPU 시뮬에서 다음 개체 상태·간접 참조 테이블을 몇 반복 앞서 당겨오기
- 함정: 명세상 no-op로 구현될 수 있음 — 효과는 실측
- 함정: STRM(한 번 쓰고 버림)은 큰 스트리밍 버퍼가 캐시를 오염시키지 않게

```
void __pldx(/*constant*/ unsigned int /*access_kind*/,
            /*constant*/ unsigned int /*cache_level*/,
            /*constant*/ unsigned int /*retention_policy*/,
            void const volatile *addr);
```

### [PaddlePaddle/Paddle-Lite](../../analyses/PaddlePaddle__Paddle-Lite.md)

- 근거: [lite/backends/arm/math/packed_sgemm.cc · prepackA_8x12 (inline asm)](https://github.com/PaddlePaddle/Paddle-Lite/blob/8c07d68f8508b722b903f366dc6a84efb2e086ef/lite/backends/arm/math/packed_sgemm.cc)
- 학습에 쓰는 법: 여러 개체 상태 배열을 동시에 훑는 CPU 루프에서 다음 캐시라인을 명시적으로 프리페치
- 함정: 하드웨어 프리페처가 잘 잡는 순차 접근에선 이득 작음 — 여러 행을 동시에 걸을 때 유효

```
"prfm   pldl1keep, [%[ptr0]]        \n"
"prfm   pldl1keep, [%[ptr0], #64]   \n"
"prfm   pldl1keep, [%[ptr1]]        \n"
...
```

### [google/XNNPACK](../../analyses/google__XNNPACK.md)

- 근거: [src/f32-gemm/4x8-aarch64-neonfma-cortex-a53.S.in · PRFM PLDL1KEEP](https://github.com/google/XNNPACK/blob/02219f6ad576c6f923871d1b9195f2c5fa006cac/src/f32-gemm/4x8-aarch64-neonfma-cortex-a53.S.in)
- 학습에 쓰는 법: 인오더 코어는 하드웨어 prefetch 가 약해 소프트웨어 prefetch 효과가 큼(추정)

```
PRFM        PLDL1KEEP,  [x3,  0]    // Prefetch A
PRFM        PLDL1KEEP, [x5,   0]    // Prefetch B
```

### [google/highway](../../analyses/google__highway.md)

- 근거: [hwy/cache_control.h · Prefetch / FlushCacheline / Pause](https://github.com/google/highway/blob/0726824ed51f0703729a438b56a4d58a0337be3c/hwy/cache_control.h), [hwy/contrib/matvec/matvec-inl.h · MatVecAddImpl (No clear win from prefetching from the next 1..3 rows.)](https://github.com/google/highway/blob/0726824ed51f0703729a438b56a4d58a0337be3c/hwy/contrib/matvec/matvec-inl.h)
- 학습에 쓰는 법: 인덱스 간접 접근(리플레이 샘플링, 이웃 목록) 에서만 prefetch 를 넣고 순차 루프엔 넣지 않음
- 함정: 순차 스트림은 하드웨어 prefetcher 가 이미 처리 — 소프트웨어 prefetch 는 측정 후에만

```
_mm_prefetch(reinterpret_cast<const char*>(p), _MM_HINT_T0);
__builtin_prefetch(p, /*write=*/0, /*hint=*/3);
```

### [libeigen/eigen](../../analyses/libeigen__eigen.md)

- 근거: [Eigen/src/Core/products/GeneralBlockPanelKernel.h · internal::prefetch(blB + (48 + 0)) / prefetch(blA + (MrPackets * (KVAL) + 16) * LhsProgress)](https://github.com/libeigen/eigen/blob/4ac692e5408be98af64a5944f2ef45ad60d421f3/Eigen/src/Core/products/GeneralBlockPanelKernel.h)
- 학습에 쓰는 법: 패킹된 연속 버퍼는 prefetch 거리를 상수로 고정해 분기 없이
- 함정: 아키텍처별로 유효한 prefetch 대상이 다름

```
internal::prefetch(blA + (MrPackets * (KVAL) + 16) * GEBPTraits::LhsProgress);
if (EIGEN_ARCH_ARM || EIGEN_ARCH_MIPS) {
  internal::prefetch(blB + (NrCols * (KVAL) + 16) * GEBPTraits::RhsProgress);
```

### [libxsmm/libxsmm](../../analyses/libxsmm__libxsmm.md)

- 근거: [src/generator_gemm_avx512_microkernel.c · ace_a_prefetch_ctrl / ace_b_prefetch_ctrl](https://github.com/libxsmm/libxsmm/blob/55c1e2da67b047420091eadf7b56898a861933ef/src/generator_gemm_avx512_microkernel.c)
- 학습에 쓰는 법: 배치된 작은 GEMM 연속 호출 시 다음 행렬 prefetch

### [pytorch/FBGEMM](../../analyses/pytorch__FBGEMM.md)

- 근거: [src/GenerateKernelU8S8S32ACC32.cc · a->prefetcht0(x86::dword_ptr(B_pf, ...))](https://github.com/pytorch/FBGEMM/blob/9419988a6dec73ef0f6c9a92e288e17f6671a341/src/GenerateKernelU8S8S32ACC32.cc), [src/EmbeddingSpMDM.cc · prefetch 인자 / prefetcht0](https://github.com/pytorch/FBGEMM/blob/9419988a6dec73ef0f6c9a92e288e17f6671a341/src/EmbeddingSpMDM.cc)
- 학습에 쓰는 법: 리플레이·임베딩처럼 인덱스로 흩어진 행을 읽을 때 몇 개 앞 인덱스를 prefetch

### [uxlfoundation/oneDNN](../../analyses/uxlfoundation__oneDNN.md)

- 근거: [src/cpu/x64/brgemm/jit_brgemm_kernel.cpp · prefetchw(ptr[reg_aux_C]) / brgemm_prfw_loop_store](https://github.com/uxlfoundation/oneDNN/blob/524046ff905374b6403985c0b0d868b08f07587d/src/cpu/x64/brgemm/jit_brgemm_kernel.cpp)
- 학습에 쓰는 법: 출력 저장 전 소유권 획득을 미리 해 RFO 지연 숨김

