# 고정밀 입력을 한 번만 읽어 amax·행방향·열방향(전치) 양자화본과 스케일을 커널 하나에서 — TMA 대량 복사 + mbarrier 다중 버퍼 (`fused-quantize-transpose-kernel`)

- 분류: `kernel-fusion`
- 병목: `memory-bandwidth`, `memory-roundtrip`, `preprocessing-cost`
- 사용 저장소: 1개

## 사례

### [NVIDIA/TransformerEngine](../../analyses/NVIDIA__TransformerEngine.md)

- 근거: [transformer_engine/common/cast/nvfp4/quantize_transpose_nvfp4.cuh · FA_CHUNK_DIM_Y / in_readable_mbar](https://github.com/NVIDIA/TransformerEngine/blob/4885d2cd3ad9074230e30abdb618a3aaedd57a48/transformer_engine/common/cast/nvfp4/quantize_transpose_nvfp4.cuh)
- 학습에 쓰는 법: 저정밀 학습의 양자화 전처리를 별도 커널 여러 개 대신 1회 읽기로 끝내 GEMM 사이 GPU 유휴·메모리 왕복 제거
- 함정: TMA 공유메모리 정렬(TMA_SHMEM_ALIGNMENT)을 맞추지 않으면 실패

```
constexpr int FA_CHUNK_DIM_Y = 128; constexpr int FA_TILE_DIM_Y = 64;
constexpr int FA_BUFFS_NUM = FA_PREFETCH_STAGES + 1;
__shared__ alignas(8) uint64_t in_readable_mbar[FA_BUFFS_NUM];
ptx::mbarrier_arrive_expect_tx(&in_readable_mbar[buff_in], shmem_buff_size);
ptx::cp_async_bulk_tensor_2d_global_to_shared(...)
```

