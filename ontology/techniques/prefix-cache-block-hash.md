# 블록 내용+부모 블록 해시 체인으로 접두사 KV 재사용, 참조 수 0 블록은 LRU 퇴출 후보 (`prefix-cache-block-hash`)

- 분류: `kv-cache`
- 병목: `algorithmic-complexity`, `kv-cache-memory`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [vllm-project/vllm](../../analyses/vllm-project__vllm.md)

- 근거: [vllm/v1/core/kv_cache_utils.py · hash_block_tokens](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/vllm/v1/core/kv_cache_utils.py), [vllm/v1/core/block_pool.py · BlockPool._maybe_evict_cached_block](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/vllm/v1/core/block_pool.py)
- 학습에 쓰는 법: 같은 프롬프트에서 여러 응답을 뽑는 GRPO·best-of-n 에서 프롬프트 KV 를 한 번만 계산한다
- 함정: xxhash 같은 비암호 해시를 쓰면 프로세스마다 NONE_HASH 시드가 무작위가 되어 인스턴스 간 공유가 깨진다(코드가 경고)
- 함정: 같은 내용 블록을 중복 제거하지 않는다(할당된 블록 id 가 바뀌지 않게 하려고)

```
def hash_block_tokens(hash_function, parent_block_hash, curr_block_token_ids, extra_keys=None):
    if not parent_block_hash:
        parent_block_hash = NONE_HASH
```

