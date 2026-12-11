# 출력 열을 SM 수에 맞춰 stripe 로 나누고 k 축이 갈라진 곳만 전역 락으로 순차 축약(stream-K 류) (`split-k-stream-k`)

- 분류: `kernel-structure`
- 병목: `load-imbalance`, `low-occupancy`, `tail-latency`
- 사용 저장소: 6개

다른 이름: K 축 분할(split-K/sliced-K)과 Stream-K(타일 경계 무시하고 K 반복을 SM 에 균등 배분 후 fixup 리덕션) / MMQ stream-k 분해 + fixup 버퍼로 부분합 정리 / M·N이 작고 K가 길면 K를 2~32 조각으로 나눠 병렬 후 합산(axpby) / SM 수 / 그리드 크기로 split_k 자동 결정(작은 K 는 회피) / SM마다 비슷한 양의 타일 '줄무늬'를 주고 k 방향으로 열 조각을 넘나들게 해 SM 활용·전역 축소 최소화 / 출력 열을 SM 수에 맞춰 stripe 로 나누고 k 축이 갈라진 곳만 전역 락으로 순차 축약(stream-K 류)

## 사례

### [IST-DASLab/marlin](../../analyses/IST-DASLab__marlin.md)

- 근거: [marlin/marlin_cuda_kernel.cu · Marlin (init_slice, barrier_acquire/barrier_release)](https://github.com/IST-DASLab/marlin/blob/1f25790bdd49fba53106164a24666dade68d7c90/marlin/marlin_cuda_kernel.cu)
- 학습에 쓰는 법: 실제 모델의 작은·어정쩡한 행렬 크기에서 SM 수에 안 나눠떨어져 생기는 꼬리 손실을 없앤다
- 함정: 전역 축소는 lock 배열 + ld.global.acquire / red.relaxed 로 직렬화하므로 workspace 를 0으로 초기화해 넘겨야 함
- 함정: 중간 합을 FP16으로 내려 쓰므로 k가 매우 큰 경우 정밀도 손실 가능(추정)

```
// Each threadblock processes one "stripe" of the B matrix with (roughly) the same size, which might involve multiple
// column "slices" ...   0 1 3 / 0 2 3 / 1 2 4
// we perform this reduction serially in L2 cache ... we write out results in FP16 (but still reduce with FP32 compute).
```

### [NVIDIA/cutlass](../../analyses/NVIDIA__cutlass.md)

- 근거: [include/cutlass/gemm/kernel/sm90_tile_scheduler_stream_k.hpp · PersistentTileSchedulerSm90StreamK (fixup, separate reduction)](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cutlass/gemm/kernel/sm90_tile_scheduler_stream_k.hpp), [media/docs/cpp/efficient_gemm.md · Parallelized Reductions](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/media/docs/cpp/efficient_gemm.md)
- 학습에 쓰는 법: M·N 이 작고 K 가 큰 GEMM(작은 배치 정책 업데이트, 가중치 기울기) 에서 SM 을 채운다
- 함정: 부분합 작업공간(workspace) 메모리 필요, fixup 리덕션 순서가 비결정적일 수 있음

```
// Persistent Thread Block (TB) scheduler leveraging stream-K decomposition
// If [splits] > 1, stream-K decomposition logic is bypassed in favor of a split-K decomposition.
// Fixup is not needed for invalid or data-parallel tiles
```

### [ggml-org/llama.cpp](../../analyses/ggml-org__llama.cpp.md)

- 근거: [ggml/src/ggml-cuda/mmq.cuh · mul_mat_q_process_tile (fixup, tmp_fixup)](https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/ggml/src/ggml-cuda/mmq.cuh)
- 학습에 쓰는 법: 타일 수가 SM 수와 안 맞을 때 k 축 분할로 SM 을 채운다
- 함정: gate/up 융합 경로는 K 를 나누지 않는다(static_assert)

### [ml-explore/mlx](../../analyses/ml-explore__mlx.md)

- 근거: [mlx/backend/metal/matmul.cpp · steel_gemm_splitk_axpby](https://github.com/ml-explore/mlx/blob/245dac1470d9179e0de202fb14455556cbe539b4/mlx/backend/metal/matmul.cpp)
- 학습에 쓰는 법: 배치 작은 가치망 역전파(가중치 기울기 = 긴 K)에서 split-K로 GPU를 채운다
- 함정: 부분합 버퍼(M*N*partitions)와 합산 커널이 추가됨

```
// As _tk grows use more partitions, as _tm * _tn grow use fewer partitions
int split_k_partitions =
    std::min(std::max(2, next_power_of_2(_tk / (_tm * _tn))), 32);
int gemm_k_iterations = (K / bk) / split_k_partitions;
```

### [triton-lang/triton](../../analyses/triton-lang__triton.md)

- 근거: [python/triton_kernels/triton_kernels/matmul_details/opt_flags_details/opt_flags_nvidia.py · compute_split_k](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/triton_kernels/triton_kernels/matmul_details/opt_flags_details/opt_flags_nvidia.py)
- 학습에 쓰는 법: 작은 배치 GEMM 은 그리드가 SM 보다 작을 때만 K 를 쪼갠다

```
split_k = n_sms // grid_size
# avoid split_k for small k
split_k = min(split_k, num_block_k // 4)
split_k = max(split_k, 1)
```

### [vllm-project/vllm](../../analyses/vllm-project__vllm.md)

- 근거: [csrc/quantization/marlin/marlin_template.h · Marlin (barrier_acquire, global_reduce_fp32)](https://github.com/vllm-project/vllm/blob/fde35c4632bbf8695f9cd8f784ad97155ff75bae/csrc/quantization/marlin/marlin_template.h)
- 학습에 쓰는 법: 배치 1 디코드처럼 M 이 작고 N·K 가 큰 GEMM 은 타일 수가 SM 수보다 적어 k 분할로 SM 을 채운다
- 함정: 블록 간 축약은 fence.acq_rel.gpu + 락 카운터로 순서를 보장해야 한다
- 함정: fp16 전역 축약은 정밀도 손실 — use_fp32_reduce 옵션 제공

```
// Each threadblock processes one "stripe" of the B matrix with (roughly) the
// same size, which might involve multiple column "slices" ...
//   0 1 3
//   0 2 3
//   1 2 4
```

