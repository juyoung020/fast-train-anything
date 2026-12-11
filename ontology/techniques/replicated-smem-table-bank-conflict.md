# 작은 코드북(256x8)을 공유메모리에 레인별로 회전 배치해 8벌 복제 — 무작위 인덱스 조회의 뱅크 충돌 제거, 입력 타일은 +1 패딩 (`replicated-smem-table-bank-conflict`)

- 분류: `memory-layout`
- 병목: `cache-miss`, `instruction-throughput`, `memory-bandwidth`
- 사용 저장소: 2개

다른 이름: 공유메모리 조회표를 레인 수만큼 복제 + 257 폭 패딩으로 뱅크 충돌 회피 / 작은 코드북(256x8)을 공유메모리에 레인별로 회전 배치해 8벌 복제 — 무작위 인덱스 조회의 뱅크 충돌 제거, 입력 타일은 +1 패딩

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

### [bitsandbytes-foundation/bitsandbytes](../../analyses/bitsandbytes-foundation__bitsandbytes.md)

- 근거: [csrc/kernels.cu · kOptimizerStatic8bit2StateBlockwise (smem_quantiles1[LANES][257])](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/csrc/kernels.cu)
- 학습에 쓰는 법: 데이터 의존 조회표(코드북·보간표)를 워프가 동시에 읽을 때 복사본·홀수 폭으로 충돌을 줄인다

```
#define LANES 2
__shared__ float smem_quantiles1[LANES][257];
const int lane_id = threadIdx.x % LANES;
smem_quantiles1[j][threadIdx.x] = smem_quantiles1[0][threadIdx.x];
```

