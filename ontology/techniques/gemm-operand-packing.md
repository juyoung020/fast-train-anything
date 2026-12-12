# A 는 L2 로 한 번 패킹(ICOPY), B 는 3*UNROLL_N 열씩 잘게 패킹(OCOPY) 하고 곧바로 커널 호출 (`gemm-operand-packing`)

- 분류: `cache-blocking`
- 병목: `cache-miss`, `memory-bandwidth`, `uncoalesced-access`
- 사용 저장소: 4개

다른 이름: A 는 L2 로 한 번 패킹(ICOPY), B 는 3*UNROLL_N 열씩 잘게 패킹(OCOPY) 하고 곧바로 커널 호출 — 막 패킹한 B 조각이 L1 에 있는 동안 사용 / A 의 mc×kc 블록을 mr 줄 마이크로패널, B 의 kc×nc 를 nr 열 마이크로패널로 연속 복사(패킹)해 마이크로커널이 단위 보폭 정렬 로드만 하게 / A·B 블록을 마이크로커널 순서대로 연속 메모리에 다시 담고 꼬리는 0으로 패딩 / PackMatrixA/PackMatrixB 로 연속 버퍼에 재배치(B 는 한 번만 패킹해 재사용)

## 사례

### [OpenMathLib/OpenBLAS](../../analyses/OpenMathLib__OpenBLAS.md)

- 근거: [driver/level3/level3.c · ICOPY_OPERATION / OCOPY_OPERATION / KERNEL_OPERATION (jjs 루프)](https://github.com/OpenMathLib/OpenBLAS/blob/603885ed3864ac951764dc752924fe206e21f274/driver/level3/level3.c)
- 학습에 쓰는 법: 패킹과 계산을 교차시켜 패킹 데이터를 캐시에서 바로 소비
- 함정: AVX-512 커널은 n≥6*UNROLL_N 일 때 최고 성능이라 조각 크기를 6배로(주석)
- 함정: bf16 은 k 를 BFLOAT16_ALIGN_K 배수로 패딩

```
/* First, we have to move data A to L2 cache */
ICOPY_OPERATION(min_l, min_i, a, lda, ls, m_from, sa);
for(jjs = js; jjs < js + min_j; jjs += min_jj){
  if (min_jj >= 3*GEMM_UNROLL_N) min_jj = 3*GEMM_UNROLL_N;
  OCOPY_OPERATION(min_l, min_jj, b, ldb, ls, jjs, sb + ...);
  KERNEL_OPERATION(min_i, min_jj, min_l, alpha, sa, sb + ..., c, ldc, m_from, jjs);
```

### [flame/blis](../../analyses/flame__blis.md)

- 근거: [docs/KernelsHowTo.md · packm / gemm microkernel 계약](https://github.com/flame/blis/blob/190611518155446aea76e7306c98c999a1a5cfdd/docs/KernelsHowTo.md)
- 학습에 쓰는 법: 같은 가중치를 반복 곱하는 추론·학습 순전파는 패킹을 한 번만(가중치 사전 패킹) 하면 비용 상각
- 함정: 작은 행렬은 패킹 비용이 계산보다 큼 → sup 경로

### [flame/how-to-optimize-gemm](../../analyses/flame__how-to-optimize-gemm.md)

- 근거: [src/MMult_4x4_15.c · PackMatrixA / PackMatrixB](https://github.com/flame/how-to-optimize-gemm/blob/40b1ec685db23e63ed92f3f60b0fef4cd193455d/src/MMult_4x4_15.c)
- 학습에 쓰는 법: 패킹이 TLB·캐시 충돌을 줄이는 효과를 단계별로 측정

### [salykova/matmul.c](../../analyses/salykova__matmul.c.md)

- 근거: [src/matmul.c · pack_panelA / pack_blockA / pack_panelB / pack_blockB](https://github.com/salykova/matmul.c/blob/bde9cb75edb1f74d9ee297abfeae605c0b9416fa/src/matmul.c)
- 학습에 쓰는 법: 반복 사용되는 가중치는 한 번만 패킹해 두고(오프라인 재배치) 매 스텝 재사용
- 함정: 정적 배열 blockA_packed[MC*KC]가 64B 정렬 — 스레드 안전하지 않음(전역)
- 함정: 패킹 자체도 OpenMP 병렬

```
for (int p = 0; p < kc; p++) {
    for (int i = 0; i < mr; i++) *blockA_packed++ = A[p * M + i];
    for (int i = mr; i < 16; i++) *blockA_packed++ = 0;
}
```

