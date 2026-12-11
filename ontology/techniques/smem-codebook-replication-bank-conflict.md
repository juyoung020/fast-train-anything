# 작은 코드북(256x8)을 공유메모리에 레인별로 회전 배치해 8벌 복제 — 무작위 인덱스 조회의 뱅크 충돌 제거, 입력 타일은 +1 패딩 (`smem-codebook-replication-bank-conflict`)

- 분류: `memory-layout`
- 병목: `instruction-throughput`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [Vahe1994/AQLM](../../analyses/Vahe1994__AQLM.md)

- 근거: [inference_lib/src/aqlm/inference_kernels/cuda_kernel.cu · Code2x8MatVec](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/inference_lib/src/aqlm/inference_kernels/cuda_kernel.cu)
- 학습에 쓰는 법: 데이터 의존 인덱스로 작은 테이블(보간표·코드북·이산 행동 임베딩)을 GPU 에서 조회할 때 복제·회전 배치로 충돌 제거
- 함정: 공유메모리 사용량이 코드북 크기 x 8 이 되어 큰 코드북엔 불가

```
for (int i = threadIdx.x; i < 2 * 256; i += blockDim.x) {
  int4 dec = codebook[i];
  #pragma unroll
  for (int j = 0; j < 8; j++)
    sh_code[8 * i + (j + lane) % 8] = dec;
}
sh_b[9 * (i / 8) + i % 8] = B[b_gl_rd + i];   // 패딩으로 뱅크 충돌 회피
```

