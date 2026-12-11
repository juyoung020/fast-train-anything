# GPU KV 를 호스트 메모리·외부 저장소로 계층 확장(HiCache), 다시 쓰일 때 비동기 적재 (`hierarchical-kv-offload`)

- 분류: `kv-cache`
- 병목: `kv-cache-memory`, `pcie-transfer`, `wallclock-eval-cost`
- 사용 저장소: 2개

다른 이름: GPU KV → 고정 CPU 메모리 → 로컬 저장(GDS) → 원격 백엔드 계층 오프로드와 재사용 / GPU KV 를 호스트 메모리·외부 저장소로 계층 확장(HiCache), 다시 쓰일 때 비동기 적재

## 사례

### [LMCache/LMCache](../../analyses/LMCache__LMCache.md)

- 근거: [lmcache/v1/memory_management.py · _resolve_pinned_alloc_free, PinnedAllocFree](https://github.com/LMCache/LMCache/blob/c8aea156c6f03d316825305415a9ca3926c3e740/lmcache/v1/memory_management.py), [lmcache/v1/gpu_connector/gds_backends/cufile.py · cufile backend](https://github.com/LMCache/LMCache/blob/c8aea156c6f03d316825305415a9ca3926c3e740/lmcache/v1/gpu_connector/gds_backends/cufile.py)
- 학습에 쓰는 법: 같은 시스템 프롬프트·문서를 반복 쓰는 RL·평가에서 프리필 KV 를 디스크까지 저장해 재계산을 없앤다
- 함정: 고정 메모리는 hugepage·NUMA 로컬 할당(alloc_hugepage_pinned_numa_ptr)을 골라야 H2D 대역폭이 나온다

### [sgl-project/sglang](../../analyses/sgl-project__sglang.md)

- 근거: [python/sglang/srt/mem_cache/memory_pool_host.py · LogicalHostPool, DeepSeekV4PagedHostPool(HostKVCache)](https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/srt/mem_cache/memory_pool_host.py), [python/sglang/kernels/jit/csrc/kvcacheio/hicache.cuh · load_nc](https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/kernels/jit/csrc/kvcacheio/hicache.cuh)
- 학습에 쓰는 법: 긴 문맥 RL 에서 GPU 에 다 안 들어가는 접두사 KV 를 호스트로 내렸다가 재사용한다
- 함정: 전송 단위(그룹 바이트)가 128B 정렬이어야 CUDA 경로가 벡터화된다(pick_group_bytes)

