# 공유메모리 조회표를 레인 수만큼 복제 + 257 폭 패딩으로 뱅크 충돌 회피 (`replicated-smem-table-bank-conflict`)

- 분류: `memory-layout`
- 병목: `cache-miss`, `instruction-throughput`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [bitsandbytes-foundation/bitsandbytes](../../analyses/bitsandbytes-foundation__bitsandbytes.md)

- 근거: [csrc/kernels.cu · kOptimizerStatic8bit2StateBlockwise (smem_quantiles1[LANES][257])](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/csrc/kernels.cu)
- 학습에 쓰는 법: 데이터 의존 조회표(코드북·보간표)를 워프가 동시에 읽을 때 복사본·홀수 폭으로 충돌을 줄인다

```
#define LANES 2
__shared__ float smem_quantiles1[LANES][257];
const int lane_id = threadIdx.x % LANES;
smem_quantiles1[j][threadIdx.x] = smem_quantiles1[0][threadIdx.x];
```

