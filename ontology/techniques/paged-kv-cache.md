# 페이지 테이블(indptr·indices·last_page_len)로 비연속 KV 페이지를 직접 읽는 어텐션 (`paged-kv-cache`)

- 분류: `kv-cache`
- 병목: `kv-cache-memory`, `memory-capacity`
- 사용 저장소: 2개

다른 이름: KV 캐시를 고정 크기 블록으로 쪼개고 블록 테이블로 간접 참조(PagedAttention) / 페이지 테이블(indptr·indices·last_page_len)로 비연속 KV 페이지를 직접 읽는 어텐션

## 사례

### [flashinfer-ai/flashinfer](../../analyses/flashinfer-ai__flashinfer.md)

- 근거: [include/flashinfer/page.cuh · paged_kv_t](https://github.com/flashinfer-ai/flashinfer/blob/a27e4bdf46a97cbcb71cadc738245ab9041f8166/include/flashinfer/page.cuh)
- 학습에 쓰는 법: 길이가 다른 궤적·버퍼를 고정 크기 페이지 풀로 관리해 단편화 없이 GPU 상주

### [vllm-project/vllm](../../analyses/vllm-project__vllm.md)

- 근거: [vllm/v1/core/block_pool.py · BlockPool](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/vllm/v1/core/block_pool.py), [vllm/v1/worker/gpu/block_table.py · BlockTable](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/vllm/v1/worker/gpu/block_table.py), [csrc/cache_kernels.cu · reshape_and_cache](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/csrc/cache_kernels.cu)
- 학습에 쓰는 법: RL 롤아웃에서 LLM 정책으로 대량 샘플링할 때(GRPO 등) 시퀀스마다 최대 길이만큼 KV 를 잡지 말고 블록 풀에서 필요한 만큼만 받아 배치 크기를 키운다
- 함정: 블록 크기를 키우면 내부 단편화가 늘고, 줄이면 블록 테이블 간접 참조와 커널 루프 오버헤드가 늘어난다
- 함정: 커널이 블록 테이블을 읽으므로 연속 메모리 가정 커널(일반 SDPA)을 그대로 쓸 수 없다

```
class BlockHashToBlockMap:
    """Cache of blocks that are used for prefix caching, from block hash to
    one or more cached blocks of the pool.
```

