# GEMM 서술자(M,N,K,ld,데이터형,플래그) 마다 m_blocking×n_blocking 누산기·완전 언롤 기계어를 직접 인코딩해 생성("build once (`runtime-jit-asm-kernel`)

- 분류: `codegen`
- 병목: `instruction-throughput`, `launch-overhead`, `register-pressure`
- 사용 저장소: 3개

다른 이름: GEMM 서술자(M,N,K,ld,데이터형,플래그) 마다 m_blocking×n_blocking 누산기·완전 언롤 기계어를 직접 인코딩해 생성("build once, deploy everywhere") / Xbyak 기반 jit_generator 로 모양·데이터형·ISA·post-op 조합마다 전용 기계어를 실행 시 생성(BRGeMM 커널 등) / asmjit 로 행/열 레지스터 블록(rowRegs×colRegs) GEMM 커널과 임베딩 조회 커널을 형태·prefetch 거리·가중치 유무별로 생성

## 사례

### [libxsmm/libxsmm](../../analyses/libxsmm__libxsmm.md)

- 근거: [src/generator_gemm_avx512_microkernel.c · i_m_blocking / i_n_blocking / l_m_vector](https://github.com/libxsmm/libxsmm/blob/55c1e2da67b047420091eadf7b56898a861933ef/src/generator_gemm_avx512_microkernel.c), [src/generator_gemm_aarch64.c · AArch64 생성기](https://github.com/libxsmm/libxsmm/blob/55c1e2da67b047420091eadf7b56898a861933ef/src/generator_gemm_aarch64.c)
- 학습에 쓰는 법: 소형 블록 행렬(관절별 6×6, 요소 강성 행렬, 소형 MLP 층) 을 형태 고정 특화 커널로
- 함정: README: 큰 크기에 쓰면 M·K 언롤로 코드가 과도해지고 캐시 타일링이 없어 비효율
- 함정: 지원 GEMM 은 alpha=1, beta∈{0,1}, TransA='N' 로 제한

```
unsigned int l_m_vector = ( i_m_blocking % i_micro_kernel_config->vector_length == 0 ) ?
    i_m_blocking/i_micro_kernel_config->vector_length : (i_m_blocking/i_micro_kernel_config->vector_length)+1;
```

### [pytorch/FBGEMM](../../analyses/pytorch__FBGEMM.md)

- 근거: [src/GenerateKernel.cc · 커널 생성 공통](https://github.com/pytorch/FBGEMM/blob/9419988a6dec73ef0f6c9a92e288e17f6671a341/src/GenerateKernel.cc), [src/EmbeddingSpMDM.cc · GenEmbeddingSpMDMLookup](https://github.com/pytorch/FBGEMM/blob/9419988a6dec73ef0f6c9a92e288e17f6671a341/src/EmbeddingSpMDM.cc)
- 학습에 쓰는 법: 추천·임베딩 학습의 CPU 조회 핫루프를 형태 특화 생성

### [uxlfoundation/oneDNN](../../analyses/uxlfoundation__oneDNN.md)

- 근거: [src/cpu/x64/jit_generator.hpp · jit_generator](https://github.com/uxlfoundation/oneDNN/blob/524046ff905374b6403985c0b0d868b08f07587d/src/cpu/x64/jit_generator.hpp), [src/cpu/x64/brgemm/jit_brgemm_kernel.cpp · jit_brgemm_kernel_t](https://github.com/uxlfoundation/oneDNN/blob/524046ff905374b6403985c0b0d868b08f07587d/src/cpu/x64/brgemm/jit_brgemm_kernel.cpp)
- 학습에 쓰는 법: 형태가 고정된 학습 루프에서는 첫 스텝에 생성된 커널을 계속 재사용
- 함정: 생성 비용이 커서 캐시 없이 매 호출 생성하면 손해 → 프리미티브 캐시

