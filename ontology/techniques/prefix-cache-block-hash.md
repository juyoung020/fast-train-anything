# Prefix KV reuse via hash chains of block content + parent block hash; zero-refcount blocks are LRU eviction candidates (`prefix-cache-block-hash`)

- Category: `kv-cache`
- Bottleneck: `algorithmic-complexity`, `kv-cache-memory`
- Repositories: 1

Also known as: Reuse prefix KV by a chain of block content + parent block hashes, with zero-refcount blocks as LRU eviction candidates

## Cases

### [vllm-project/vllm](../../analyses/vllm-project__vllm.md)

- Evidence: [vllm/v1/core/kv_cache_utils.py · hash_block_tokens](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/vllm/v1/core/kv_cache_utils.py), [vllm/v1/core/block_pool.py · BlockPool._maybe_evict_cached_block](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/vllm/v1/core/block_pool.py)
- Use in training: In GRPO and best-of-n where several responses are drawn from the same prompt, compute the prompt KV only once
- Pitfalls: Using a non-cryptographic hash such as xxhash makes the NONE_HASH seed random per process and breaks sharing across instances (the code warns)
- Pitfalls: Blocks with the same content are not deduplicated (so that allocated block ids do not change)

```
def hash_block_tokens(hash_function, parent_block_hash, curr_block_token_ids, extra_keys=None):
    if not parent_block_hash:
        parent_block_hash = NONE_HASH
```

