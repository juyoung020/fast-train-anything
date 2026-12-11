# CUB 블록 수준 프리미티브(BlockRadixSort 등)를 커널 안에서 써서 직접 짠 smem 정렬·축약 대체 (`cub-block-primitives`)

- 분류: `thread-sync-reduction`
- 병목: `developer-time`, `instruction-throughput`
- 사용 저장소: 1개

## 사례

### [NVIDIA/accelerated-computing-hub](../../analyses/NVIDIA__accelerated-computing-hub.md)

- 근거: [resources/blogs/modern_cuda_cpp_blogpost/code_steps/6_span_nvtx_cub_container_pinned_stream.cu · computeMedian (cub::BlockRadixSort)](https://github.com/NVIDIA/accelerated-computing-hub/blob/bb3d1dbc6bda28922afe3a4dfe56b75b23df7857/resources/blogs/modern_cuda_cpp_blogpost/code_steps/6_span_nvtx_cub_container_pinned_stream.cu), [tutorials/cuda-cpp/notebooks/03.06-Cooperative-Algorithms/Sources · 협력 알고리즘](https://github.com/NVIDIA/accelerated-computing-hub/blob/bb3d1dbc6bda28922afe3a4dfe56b75b23df7857/tutorials/cuda-cpp/notebooks/03.06-Cooperative-Algorithms/Sources)
- 학습에 쓰는 법: 환경별 정렬·top-k·스캔(우선순위 리플레이, 보상 순위)을 블록 프리미티브로

```
using BlockRadixSort = cub::BlockRadixSort<pixel_t, TILE_WIDTH, 1, cub::NullType, 4, true,
    cub::BLOCK_SCAN_WARP_SCANS, cudaSharedMemBankSizeFourByte, TILE_WIDTH>;
__shared__ typename BlockRadixSort::TempStorage temp_storage;
BlockRadixSort(temp_storage).Sort(thread_keys);
```

