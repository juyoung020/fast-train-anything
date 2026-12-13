# Share KV pages keyed by token sequences in a radix tree with node splitting, lock_ref, and per-policy eviction (LRU/LFU/FIFO) (`radix-tree-prefix-cache`)

- Category: `kv-cache`
- Bottleneck: `algorithmic-complexity`, `kv-cache-memory`
- Repositories: 2

Also known as: Router dynamic_prompt radix cache / Share KV pages by using the token sequence as a radix-tree key, with node splitting, lock_ref and per-policy eviction (LRU/LFU/FIFO)

## Cases

### [ModelTC/LightLLM](../../analyses/ModelTC__LightLLM.md)

- Evidence: [lightllm/server/router/dynamic_prompt/radix_cache.py · RadixCache](https://github.com/ModelTC/LightLLM/blob/9689562ef3489972ccc941f5aae38c241b546d07/lightllm/server/router/dynamic_prompt/radix_cache.py)
- Use in training: Share common prompts in GRPO

### [sgl-project/sglang](../../analyses/sgl-project__sglang.md)

- Evidence: [python/sglang/srt/mem_cache/radix_cache.py · RadixCache.match_prefix, TreeNode](https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/srt/mem_cache/radix_cache.py), [python/sglang/srt/mem_cache/evict_policy.py · LRUStrategy, LFUStrategy](https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/srt/mem_cache/evict_policy.py)
- Use in training: In cases where prefixes branch like a tree, such as multi-turn conversations and agent RL rollouts, share the common KV with a tree
- Pitfalls: If page_size>1 the match length is rounded down to a page boundary - partial pages cannot be reused
- Pitfalls: Nodes used by running requests must be protected from eviction with lock_ref

```
def match(self, other: RadixKey, page_size: int = 1) -> int:
    """Logical-unit prefix length shared with ``other``. Result is rounded down to ``page_size``."""
class TreeNode:
    ...
    self.lock_ref = 0
```

