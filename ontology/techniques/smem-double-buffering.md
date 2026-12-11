# 공유메모리 2중 버퍼로 다음 타일 로드와 현재 타일 계산 겹치기 (`smem-double-buffering`)

- 분류: `async-pipelining`
- 병목: `latency-bound`, `memory-bandwidth`
- 사용 저장소: 2개

다른 이름: smem 2단 버퍼 + 스레드 절반은 적재, 절반은 계산하는 파이프라인 분담 / 공유메모리 2중 버퍼로 다음 타일 로드와 현재 타일 계산 겹치기

## 사례

### [leimao/CUDA-GEMM-Optimization](../../analyses/leimao__CUDA-GEMM-Optimization.md)

- 근거: [src/06_2d_block_tiling_2d_warp_tiling_2d_thread_tiling_matrix_transpose_vectorized_memory_access_double_buffered.cu · NUM_PIPELINES{2U}, NUM_THREADS_PER_PIPELINE](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/src/06_2d_block_tiling_2d_warp_tiling_2d_thread_tiling_matrix_transpose_vectorized_memory_access_double_buffered.cu)
- 학습에 쓰는 법: 하드웨어 비동기 복사가 없는 구형 GPU에서 워프 역할 분담으로 적재 지연 숨기기
- 함정: README 표에 이 변형 수치는 없음 — 효과 미확인
- 함정: cp.async 없는 소프트웨어 이중 버퍼는 Ampere 이후 cp.async/TMA 판보다 약함

```
constexpr size_t NUM_PIPELINES{2U};
constexpr size_t NUM_THREADS_PER_PIPELINE{NUM_THREADS / NUM_PIPELINES};
__shared__ T B_thread_block_tile[NUM_PIPELINES][BLOCK_TILE_SIZE_K][BLOCK_TILE_SIZE_X];
```

### [siboehm/SGEMM_CUDA](../../analyses/siboehm__SGEMM_CUDA.md)

- 근거: [src/kernels/11_kernel_double_buffering.cuh · doubleBufferIdx](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels/11_kernel_double_buffering.cuh), [src/kernels/12_kernel_double_buffering.cuh · sgemmDoubleBuffering2](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels/12_kernel_double_buffering.cuh)
- 효과: claim: 11번 17278.3 GFLOP/s — 워프타일(21779.3)보다 느림; source: README.md; conditions: A6000
- 학습에 쓰는 법: 겹치기는 cp.async/TMA 기반 다단 파이프라인으로 해야 효과, 손 분할은 측정 후 판단
- 함정: cp.async 없이 스레드 분할로 겹치면 오히려 느려짐(README 표에서 10번보다 낮음) — 하드웨어 비동기 복사(cp.async/TMA)가 필요

```
bool doubleBufferIdx = threadIdx.x >= (NUM_THREADS / 2);  // 스레드 절반은 로드, 절반은 계산
```

