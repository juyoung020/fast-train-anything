# Read high-precision input once and produce amax, row-wise and column-wise (transposed) quantized copies and scales in one kernel: TMA bulk copy + mbarrier multi-buffering (`fused-quantize-transpose-kernel`)

- Category: `kernel-fusion`
- Bottleneck: `memory-bandwidth`, `memory-roundtrip`, `preprocessing-cost`
- Repositories: 1

Also known as: Read the high-precision input once and produce amax, row-wise and column-wise (transposed) quantized copies and scales in a single kernel - TMA bulk copy + mbarrier multi-buffering

## Cases

### [NVIDIA/TransformerEngine](../../analyses/NVIDIA__TransformerEngine.md)

- Evidence: [transformer_engine/common/cast/nvfp4/quantize_transpose_nvfp4.cuh · FA_CHUNK_DIM_Y / in_readable_mbar](https://github.com/NVIDIA/TransformerEngine/blob/4885d2cd3ad9074230e30abdb618a3aaedd57a48/transformer_engine/common/cast/nvfp4/quantize_transpose_nvfp4.cuh)
- Use in training: Finish quantization preprocessing for low-precision training with one read instead of several separate kernels, removing GPU idle time and memory round-trips between GEMMs
- Pitfalls: Fails unless the TMA shared-memory alignment (TMA_SHMEM_ALIGNMENT) is satisfied

```
constexpr int FA_CHUNK_DIM_Y = 128; constexpr int FA_TILE_DIM_Y = 64;
constexpr int FA_BUFFS_NUM = FA_PREFETCH_STAGES + 1;
__shared__ alignas(8) uint64_t in_readable_mbar[FA_BUFFS_NUM];
ptx::mbarrier_arrive_expect_tx(&in_readable_mbar[buff_in], shmem_buff_size);
ptx::cp_async_bulk_tensor_2d_global_to_shared(...)
```

