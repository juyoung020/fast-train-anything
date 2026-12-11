# 한 번만 지나가는 데이터는 ld.global.L1::no_allocate(비시간적) 적재로 캐시 오염 방지 (`streaming-no-allocate-access`)

- 분류: `memory-layout`
- 병목: `cache-miss`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [sgl-project/sglang](../../analyses/sgl-project__sglang.md)

- 근거: [python/sglang/kernels/jit/csrc/kvcacheio/hicache.cuh · load_nc](https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/kernels/jit/csrc/kvcacheio/hicache.cuh)
- 학습에 쓰는 법: 리플레이 버퍼 복사·체크포인트 쓰기처럼 재사용 없는 대량 복사 커널은 비시간적 적재·저장으로 계산 커널의 캐시를 지킨다
- 함정: ROCm 은 PTX 가 없어 __builtin_nontemporal_load 로, 32비트 여러 개로 쪼개면 벡터화·힌트가 사라질 수 있음(주석)

```
SGL_DEVICE uint2 load_nc(const uint2* __restrict__ src) {
  uint32_t tmp0, tmp1;
  asm volatile("ld.global.L1::no_allocate.v2.b32 {%0,%1},[%2];" : "=r"(tmp0), "=r"(tmp1) : "l"(src));
```

