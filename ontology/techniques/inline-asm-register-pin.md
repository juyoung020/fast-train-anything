# 빈 inline asm 제약("+x", "+w,m") 으로 누산기·lhs 패킷을 레지스터에 고정해 GCC/clang 의 불필요한 spill 방지 (`inline-asm-register-pin`)

- 분류: `registers-occupancy`
- 병목: `register-pressure`
- 사용 저장소: 1개

## 사례

### [libeigen/eigen](../../analyses/libeigen__eigen.md)

- 근거: [Eigen/src/Core/products/GeneralBlockPanelKernel.h · gebp_sse_spilling_workaround / gebp_avx_clang_spilling_workaround / gebp_neon_3p_workaround](https://github.com/libeigen/eigen/blob/4ac692e5408be98af64a5944f2ef45ad60d421f3/Eigen/src/Core/products/GeneralBlockPanelKernel.h)
- 학습에 쓰는 법: 인트린식 커널이 objdump 에 스택 load/store 가 보이면 빈 asm 으로 값 고정
- 함정: 컴파일러·버전별로 필요 여부가 다름(EIGEN_GNUC_STRICT_AT_LEAST 조건) — 생성 어셈블리 확인 필수
- 함정: 제약을 너무 강하게 걸면 레지스터 부족 시 컴파일 실패 → 메모리 대안(",m") 허용

```
// GCC SSE: prevent register spilling for LHS packets and accumulators.
__asm__("" : "+x"(ACC[0]), "+x"(ACC[1]), "+x"(ACC[2]), "+x"(ACC[3]),
             "+x"(ACC[4]), "+x"(ACC[5]), "+x"(ACC[6]), "+x"(ACC[7]));
__asm__("" : "+w,m"(A[0]), "+w,m"(A[1]), "+w,m"(A[2]));   // NEON 3p
```

