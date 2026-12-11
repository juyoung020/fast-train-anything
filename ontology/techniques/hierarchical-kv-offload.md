# GPU KV 를 호스트 메모리·외부 저장소로 계층 확장(HiCache), 다시 쓰일 때 비동기 적재 (`hierarchical-kv-offload`)

- 분류: `kv-cache`
- 병목: `kv-cache-memory`, `pcie-transfer`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [sgl-project/sglang](../../analyses/sgl-project__sglang.md)

- 근거: [python/sglang/srt/mem_cache/memory_pool_host.py · LogicalHostPool, DeepSeekV4PagedHostPool(HostKVCache)](https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/srt/mem_cache/memory_pool_host.py), [python/sglang/kernels/jit/csrc/kvcacheio/hicache.cuh · load_nc](https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/kernels/jit/csrc/kvcacheio/hicache.cuh)
- 학습에 쓰는 법: 긴 문맥 RL 에서 GPU 에 다 안 들어가는 접두사 KV 를 호스트로 내렸다가 재사용한다
- 함정: 전송 단위(그룹 바이트)가 128B 정렬이어야 CUDA 경로가 벡터화된다(pick_group_bytes)

