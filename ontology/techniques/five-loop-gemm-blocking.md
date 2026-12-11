# mc=256, kc=128 블록으로 A 블록을 L2 에 유지 (`five-loop-gemm-blocking`)

- 분류: `cache-blocking`
- 병목: `cache-miss`, `load-imbalance`, `memory-bandwidth`
- 사용 저장소: 3개

다른 이름: GotoBLAS/BLIS 5중 루프 — jc(nc, L3) → pc(kc, L1·L2) → ic(mc, L2) → jr(nr) → ir(mr) → 마이크로커널, 루프 4개를 스레드 병렬 대상으로 / level3 드라이버 — js(GEMM_R) → ls(GEMM_Q) → is(GEMM_P), 남은 크기가 블록의 2배 미만이면 절반으로 쪼개 마지막 블록 불균형 방지 / mc=256, kc=128 블록으로 A 블록을 L2 에 유지

## 사례

### [OpenMathLib/OpenBLAS](../../analyses/OpenMathLib__OpenBLAS.md)

- 근거: [driver/level3/level3.c · GEMM_P / GEMM_Q / GEMM_R 루프](https://github.com/OpenMathLib/OpenBLAS/blob/603885ed3864ac951764dc752924fe206e21f274/driver/level3/level3.c)
- 학습에 쓰는 법: 블록 경계에서 남은 크기를 반씩 나누면 마지막 조각이 작아 생기는 효율 저하가 사라짐
- 함정: kc 가 줄면 mc(gemm_p) 를 늘려 L2 사용량(l2size=P*Q) 을 일정하게

```
if (min_l >= GEMM_Q * 2) { min_l = GEMM_Q; }
else { if (min_l > GEMM_Q) {
    min_l = ((min_l / 2 + GEMM_UNROLL_M - 1)/GEMM_UNROLL_M) * GEMM_UNROLL_M; }
  gemm_p = ((l2size / min_l + GEMM_UNROLL_M - 1)/GEMM_UNROLL_M) * GEMM_UNROLL_M;
  while (gemm_p * min_l > l2size) gemm_p -= GEMM_UNROLL_M; }
```

### [flame/blis](../../analyses/flame__blis.md)

- 근거: [docs/Multithreading.md · five loops around the microkernel (IPDPS'14)](https://github.com/flame/blis/blob/190611518155446aea76e7306c98c999a1a5cfdd/docs/Multithreading.md), [config/haswell/bli_cntx_init_haswell.c · bli_blksz_init_easy(BLIS_MC/KC/NC)](https://github.com/flame/blis/blob/190611518155446aea76e7306c98c999a1a5cfdd/config/haswell/bli_cntx_init_haswell.c)
- 학습에 쓰는 법: CPU 에서 직접 GEMM 을 짤 때 블록 구조의 기준선 — 마이크로커널만 ISA 별로 갈아끼움
- 함정: trsm 은 반복 간 의존 때문에 5개 중 3개 루프만 병렬 가능(문서)
- 함정: 블록 크기는 s/d/c/z 데이터형별로 따로(위 열 순서)

```
bli_blksz_init_easy( &blkszs[ BLIS_MR ],     6,     6,     3,     3 );
bli_blksz_init_easy( &blkszs[ BLIS_NR ],    16,     8,     8,     4 );
bli_blksz_init_easy( &blkszs[ BLIS_MC ],   168,    72,    75,   192 );
bli_blksz_init_easy( &blkszs[ BLIS_KC ],   256,   256,   256,   256 );
bli_blksz_init_easy( &blkszs[ BLIS_NC ],  4080,  4080,  4080,  4080 );
```

### [flame/how-to-optimize-gemm](../../analyses/flame__how-to-optimize-gemm.md)

- 근거: [src/MMult_4x4_15.c · #define mc 256 / #define kc 128](https://github.com/flame/how-to-optimize-gemm/blob/40b1ec685db23e63ed92f3f60b0fef4cd193455d/src/MMult_4x4_15.c)
- 학습에 쓰는 법: 블록 도입 전후 그래프로 '큰 행렬에서 성능 붕괴' 를 확인하는 실험 설계

