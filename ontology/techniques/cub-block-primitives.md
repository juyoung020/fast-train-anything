# Use CUB block-level primitives (BlockRadixSort etc.) inside kernels instead of hand-written smem sort/reduce (`cub-block-primitives`)

- Category: `thread-sync-reduction`
- Bottleneck: `developer-time`, `instruction-throughput`
- Repositories: 1

Also known as: Use CUB block-level primitives (BlockRadixSort, etc.) inside kernels to replace hand-written smem sort and reduction

## Cases

### [NVIDIA/accelerated-computing-hub](../../analyses/NVIDIA__accelerated-computing-hub.md)

- Evidence: [resources/blogs/modern_cuda_cpp_blogpost/code_steps/6_span_nvtx_cub_container_pinned_stream.cu · computeMedian (cub::BlockRadixSort)](https://github.com/NVIDIA/accelerated-computing-hub/blob/bb3d1dbc6bda28922afe3a4dfe56b75b23df7857/resources/blogs/modern_cuda_cpp_blogpost/code_steps/6_span_nvtx_cub_container_pinned_stream.cu), [tutorials/cuda-cpp/notebooks/03.06-Cooperative-Algorithms/Sources · cooperative algorithms](https://github.com/NVIDIA/accelerated-computing-hub/blob/bb3d1dbc6bda28922afe3a4dfe56b75b23df7857/tutorials/cuda-cpp/notebooks/03.06-Cooperative-Algorithms/Sources)
- Use in training: Per-environment sort, top-k and scan (prioritized replay, reward ranking) with block primitives

```
using BlockRadixSort = cub::BlockRadixSort<pixel_t, TILE_WIDTH, 1, cub::NullType, 4, true,
    cub::BLOCK_SCAN_WARP_SCANS, cudaSharedMemBankSizeFourByte, TILE_WIDTH>;
__shared__ typename BlockRadixSort::TempStorage temp_storage;
BlockRadixSort(temp_storage).Sort(thread_keys);
```

