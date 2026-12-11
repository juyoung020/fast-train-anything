# 블록·워프·스레드 3단 타일링과 레지스터 외적 누적 (`hierarchical-tiling-block-warp-thread`)

- 분류: `cache-blocking`
- 병목: `instruction-throughput`, `memory-bandwidth`, `tensor-core-underuse`
- 사용 저장소: 3개

다른 이름: CTA→워프→MMA 명령 계층 타일 루프(메인루프 1회 = 1 stage) / 블록 타일(smem) → 워프 타일 → 스레드 타일(레지스터 외적) 3단 계층 타일링 / 블록·워프·스레드 3단 타일링과 레지스터 외적 누적

## 사례

### [NVIDIA/cutlass](../../analyses/NVIDIA__cutlass.md)

- 근거: [media/docs/cpp/efficient_gemm.md · Hierarchical Structure](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/media/docs/cpp/efficient_gemm.md)
- 학습에 쓰는 법: 학습 GEMM 을 직접 짜거나 튜닝할 때 CTA 타일·워프 타일·MMA 형상을 이 계층으로 설명하고 고른다
- 함정: 누산기가 스레드 레지스터의 절반 이상을 차지해 occupancy 가 낮다 → 지연은 소프트웨어 파이프라인으로 숨긴다(문서)

```
for cta_k ...            // "GEMM mainloop" - no unrolling, one iteration = one "stage"
  for warp_n, warp_m ...
    for warp_k ...       // fully unroll across CtaTileK
      for mma_k, mma_n, mma_m: mma_instruction(d, a, b, c);
```

### [leimao/CUDA-GEMM-Optimization](../../analyses/leimao__CUDA-GEMM-Optimization.md)

- 근거: [src/06_2d_block_tiling_2d_warp_tiling_2d_thread_tiling_matrix_transpose_vectorized_memory_access.cu · compute_thread_tile_results / process_data_from_shared_memory_using_register_file_vectorized](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/src/06_2d_block_tiling_2d_warp_tiling_2d_thread_tiling_matrix_transpose_vectorized_memory_access.cu)
- 효과: claim: V02 2.66 → V04 13.0 → V06 vec 20.2 TFLOPS; source: README.md; conditions: RTX 3090 FP32
- 학습에 쓰는 법: 정책망 배치 GEMM을 직접 쓸 때 smem 재사용·레지스터 재사용을 단계별로 쌓는 틀
- 함정: 모든 타일 크기를 템플릿 인자로 두고 static_assert로 나눠떨어짐 확인 — 런타임 크기로 두면 레지스터 배열이 로컬메모리로 감

```
for (k_i = 0; k_i < BLOCK_TILE_SIZE_K; ++k_i) {
  load_..._to_register_file_vectorized(A_thread_block_tile_transposed[k_i], A_vals, ...);
  load_..._to_register_file_vectorized(B_thread_block_tile[k_i], B_vals, ...);
  compute_thread_tile_results(A_vals, B_vals, C_thread_results); // 외적 누적
}
```

### [siboehm/SGEMM_CUDA](../../analyses/siboehm__SGEMM_CUDA.md)

- 근거: [src/kernels/10_kernel_warptiling.cuh · wt::processFromSmem](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels/10_kernel_warptiling.cuh), [src/kernels/5_kernel_2D_blocktiling.cuh · sgemm2DBlocktiling](https://github.com/siboehm/SGEMM_CUDA/blob/5a7dcc513d951ba764d51bc9d587b3163f3a894d/src/kernels/5_kernel_2D_blocktiling.cuh)
- 효과: claim: 1D 블록타일 8474.7 → 2D 15971.7 → 워프타일 21779.3 GFLOP/s; source: README.md; conditions: A6000, 4096^3 FP32
- 학습에 쓰는 법: 정책 MLP 소형 GEMM 이나 시뮬 행렬 연산을 직접 짤 때 블록→워프→스레드 타일로 재사용 인자를 키운다
- 함정: 스레드당 결과 TM*TN 이 크면 레지스터 압박으로 occupancy 하락 — 레지스터 수를 ncu 로 확인
- 함정: 워프 타일 크기 조건((BN/WN)*(BM/WM)==NUM_WARPS 등) 위반 시 결과가 틀림

```
for (uint dotIdx = 0; dotIdx < BK; ++dotIdx) {
  for (i < TM) regM[wSubRowIdx*TM+i] = As[(dotIdx*BM)+warpRow*WM+wSubRowIdx*WSUBM+threadRowInWarp*TM+i];
  for (i < TN) regN[wSubColIdx*TN+i] = Bs[(dotIdx*BN)+warpCol*WN+wSubColIdx*WSUBN+threadColInWarp*TN+i];
  threadResults[...] += regM[...] * regN[...];   // TMxTN 외적, 공유메모리 1회 읽기당 FMA TM*TN 회
```

