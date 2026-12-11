# RDMA 메모리 등록(핀·키 발급)을 구간 트리 + LRU 등록 캐시로 재사용 (`registration-cache-lru`)

- 분류: `memory-layout`
- 병목: `latency-bound`, `pcie-transfer`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [openucx/ucx](../../analyses/openucx__ucx.md)

- 근거: [src/ucs/memory/rcache.inl · ucs_rcache_region_lru_get / put](https://github.com/openucx/ucx/blob/b8816ba31116e947681a2259fb3398b00e59d4a9/src/ucs/memory/rcache.inl), [src/ucs/memory/rcache.c · ucs_rcache_t](https://github.com/openucx/ucx/blob/b8816ba31116e947681a2259fb3398b00e59d4a9/src/ucs/memory/rcache.c)
- 학습에 쓰는 법: 핀 메모리·cudaHostRegister 도 매 스텝 하지 말고 한 번 등록해 재사용(버퍼 풀)
- 함정: 사용자가 free 후 재할당한 구간을 무효화하려면 메모리 이벤트 훅 필요

