# 패킹·캐시 채우기·malloc 없이 원본 행렬에서 바로 RM×RN 타일 계산(C = Aᵀ·B 연속 배치 전제), 타일을 스레드에 duty 단위로 균등 분배 (`small-matrix-no-pack-path`)

- 분류: `cache-blocking`
- 병목: `launch-overhead`, `memory-roundtrip`, `preprocessing-cost`
- 사용 저장소: 3개

다른 이름: SVE 작은 행렬 전용 sgemm_small_kernel_{nn,nt,tn} — 패킹 없이 바로 계산 / sup(small/unpacked) 경로 — m,n,k 중 하나라도 임계(MT/NT/KT=201) 미만이면 패킹을 건너뛰고 원본 보폭에서 바로 계산하는 전용 커널 / 패킹·캐시 채우기·malloc 없이 원본 행렬에서 바로 RM×RN 타일 계산(C = Aᵀ·B 연속 배치 전제), 타일을 스레드에 duty 단위로 균등 분배

## 사례

### [Mozilla-Ocho/llamafile](../../analyses/Mozilla-Ocho__llamafile.md)

- 근거: [llamafile/tinyblas_cpu.h · tinyBLAS::gemm<RM, RN> (duty = (tiles + nth - 1) / nth)](https://github.com/Mozilla-Ocho/llamafile/blob/389ca81d4bdd5bfe0f2be86dfae3a05cb7606cff/llamafile/tinyblas_cpu.h)
- 학습에 쓰는 법: LLM·정책 추론의 '가중치 행 × 활성' 곱처럼 A 가 이미 행 연속(Aᵀ) 일 때 패킹 생략
- 함정: 캐시를 넘는 큰 행렬에서는 블록킹·패킹 있는 BLAS 보다 불리(헤더 주석 전제: 캐시에 들어가는 행렬)

```
long tiles = xtiles * ytiles;
long duty = (tiles + nth - 1) / nth;
long start = duty * ith;
...
Cv[j][i] = madd(load<V>(INDEX(A, lda, ii + i, chunk + l)),
                load<V>(INDEX(B, ldb, jj + j, chunk + l)), Cv[j][i]);
```

### [OpenMathLib/OpenBLAS](../../analyses/OpenMathLib__OpenBLAS.md)

- 근거: [kernel/arm64/sgemm_small_kernel_nn_sve.c · sgemm_small_kernel_nn](https://github.com/OpenMathLib/OpenBLAS/blob/603885ed3864ac951764dc752924fe206e21f274/kernel/arm64/sgemm_small_kernel_nn_sve.c)
- 학습에 쓰는 법: 소형 정책망 GEMM

### [flame/blis](../../analyses/flame__blis.md)

- 근거: [config/haswell/bli_cntx_init_haswell.c · BLIS_MT / BLIS_NT / BLIS_KT = 201, BLIS_MR_SUP](https://github.com/flame/blis/blob/190611518155446aea76e7306c98c999a1a5cfdd/config/haswell/bli_cntx_init_haswell.c), [kernels/haswell/3/sup/bli_gemmsup_rd_haswell_asm_d6x8m.c · gemmsup rd 커널](https://github.com/flame/blis/blob/190611518155446aea76e7306c98c999a1a5cfdd/kernels/haswell/3/sup/bli_gemmsup_rd_haswell_asm_d6x8m.c), [docs/PerformanceSmall.md · 작은 행렬 성능](https://github.com/flame/blis/blob/190611518155446aea76e7306c98c999a1a5cfdd/docs/PerformanceSmall.md)
- 학습에 쓰는 법: RL 정책(배치 수십·은닉 64~256) GEMM 은 패킹 없는 경로가 지배적 — 작은 행렬용 커널을 따로 둠
- 함정: 행/열 우선(rd/rv) 저장에 따라 커널 변형이 다름

```
bli_blksz_init_easy( &blkszs[ BLIS_MT ],  201,  201,   -1,   -1 );
```

