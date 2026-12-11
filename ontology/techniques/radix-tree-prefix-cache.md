# 토큰 열을 기수 트리 키로 KV 페이지를 공유, 노드 분할·lock_ref·정책별 퇴출(LRU/LFU/FIFO) (`radix-tree-prefix-cache`)

- 분류: `kv-cache`
- 병목: `algorithmic-complexity`, `kv-cache-memory`
- 사용 저장소: 2개

다른 이름: 라우터의 dynamic_prompt radix 캐시 / 토큰 열을 기수 트리 키로 KV 페이지를 공유, 노드 분할·lock_ref·정책별 퇴출(LRU/LFU/FIFO)

## 사례

### [ModelTC/LightLLM](../../analyses/ModelTC__LightLLM.md)

- 근거: [lightllm/server/router/dynamic_prompt/radix_cache.py · RadixCache](https://github.com/ModelTC/LightLLM/blob/9689562ef3489972ccc941f5aae38c241b546d07/lightllm/server/router/dynamic_prompt/radix_cache.py)
- 학습에 쓰는 법: GRPO 공통 프롬프트 공유

### [sgl-project/sglang](../../analyses/sgl-project__sglang.md)

- 근거: [python/sglang/srt/mem_cache/radix_cache.py · RadixCache.match_prefix, TreeNode](https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/srt/mem_cache/radix_cache.py), [python/sglang/srt/mem_cache/evict_policy.py · LRUStrategy, LFUStrategy](https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/srt/mem_cache/evict_policy.py)
- 학습에 쓰는 법: 다회차 대화·에이전트 RL 롤아웃처럼 접두사가 가지처럼 갈라지는 경우 트리로 공통 KV 를 공유한다
- 함정: page_size>1 이면 일치 길이를 페이지 경계로 내림 — 부분 페이지는 재사용 못 함
- 함정: 실행 중 요청이 쓰는 노드는 lock_ref 로 퇴출에서 보호해야 한다

```
def match(self, other: RadixKey, page_size: int = 1) -> int:
    """Logical-unit prefix length shared with ``other``. Result is rounded down to ``page_size``."""
class TreeNode:
    ...
    self.lock_ref = 0
```

