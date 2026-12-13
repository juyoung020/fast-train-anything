# Attention reading non-contiguous KV pages directly via page tables (indptr, indices, last_page_len) (`paged-kv-cache`)

- Category: `kv-cache`
- Bottleneck: `kv-cache-memory`, `memory-capacity`
- Repositories: 2

Also known as: Attention that reads non-contiguous KV pages directly via a page table (indptr, indices, last_page_len) / Split the KV cache into fixed-size blocks and reference them indirectly through a block table (PagedAttention)

## Cases

### [flashinfer-ai/flashinfer](../../analyses/flashinfer-ai__flashinfer.md)

- Evidence: [include/flashinfer/page.cuh · paged_kv_t](https://github.com/flashinfer-ai/flashinfer/blob/a27e4bdf46a97cbcb71cadc738245ab9041f8166/include/flashinfer/page.cuh)
- Use in training: Manage trajectories/buffers of different lengths in a fixed-size page pool to stay GPU-resident without fragmentation

### [vllm-project/vllm](../../analyses/vllm-project__vllm.md)

- Evidence: [vllm/v1/core/block_pool.py · BlockPool](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/vllm/v1/core/block_pool.py), [vllm/v1/worker/gpu/block_table.py · BlockTable](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/vllm/v1/worker/gpu/block_table.py), [csrc/cache_kernels.cu · reshape_and_cache](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/csrc/cache_kernels.cu)
- Use in training: When sampling in bulk with an LLM policy in RL rollouts (GRPO, etc.), do not reserve max-length KV per sequence but take only what is needed from a block pool to enlarge the batch
- Pitfalls: Raising the block size increases internal fragmentation, and lowering it increases block-table indirection and kernel loop overhead
- Pitfalls: The kernel reads the block table so kernels assuming contiguous memory (generic SDPA) cannot be used as is

```
class BlockHashToBlockMap:
    """Cache of blocks that are used for prefix caching, from block hash to
    one or more cached blocks of the pool.
```

