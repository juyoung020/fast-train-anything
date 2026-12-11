# 그리드=SM 수 지속 커널 + 호스트가 미리 만든 SM별 타일 순서 표 (`persistent-tile-scheduler`)

- 분류: `scheduling-batching`
- 병목: `cache-miss`, `gpu-idle`, `launch-overhead`, `load-imbalance`, `tail-latency`
- 사용 저장소: 4개

다른 이름: SM 수(148) 대신 128블록 정적 지속 스케줄 / SM 수만큼 지속 CTA 를 띄우고 타일 스케줄러가 출력 타일을 순회 배정(클러스터·래스터 스위즐) / SM 수만큼만 프로그램을 띄우고 타일을 NUM_SMS 간격으로 도는 영속 matmul + GROUP_M 스위즐 / 그리드=SM 수 지속 커널 + 호스트가 미리 만든 SM별 타일 순서 표

## 사례

### [NVIDIA/cutlass](../../analyses/NVIDIA__cutlass.md)

- 근거: [include/cutlass/gemm/kernel/sm90_tile_scheduler.hpp · get_work_idx_m_and_n (log_swizzle_size, RasterOrder)](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cutlass/gemm/kernel/sm90_tile_scheduler.hpp), [include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_pingpong.hpp · scheduler.fetch_next_work](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_pingpong.hpp)
- 학습에 쓰는 법: 많은 작은 작업(배치 GEMM, 개체별 커널)을 SM 수 만큼의 상주 블록이 큐로 처리하게 해 launch·꼬리를 줄인다
- 함정: 지속 커널은 이전 타일의 에필로그와 다음 타일 로드를 겹칠 수 있지만, 타일 수가 SM 수의 배수가 아니면 마지막 웨이브 꼬리 발생 → Stream-K

```
offset = cluster_id & ((1 << log_swizzle_size) - 1);
extra = cluster_id >> log_swizzle_size;
divmod_cluster_blk_major(cluster_idx_minor_div_swizzle, cluster_idx_major, extra);
cluster_idx_minor = cluster_idx_minor_div_swizzle * (1 << log_swizzle_size) + offset;
```

### [gau-nernst/learn-cuda](../../analyses/gau-nernst__learn-cuda.md)

- 근거: [02_matmul_sm100/README.md · v7a (small details - 148 blocks) / v7b (128 blocks)](https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/02_matmul_sm100/README.md)
- 효과: claim: 1293 → 1316 TFLOPS; source: 02_matmul_sm100/README.md; conditions: B200 4096^3, 8192에서는 역전(1283 → 1239)
- 학습에 쓰는 법: 고정 크기 학습 GEMM에서는 블록 수를 타일 수의 약수로 맞춘다
- 함정: 타일 수가 블록 수로 나눠떨어지게(wave quantization) 크기별로 다름

### [pranjalssh/fast.cu](../../analyses/pranjalssh__fast.cu.md)

- 근거: [h100/matmul/matmul_12.cuh · Schedule<2,...>::next / runKernel12 (kernel<<<NUM_SM,...>>>)](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_12.cuh)
- 학습에 쓰는 법: 여러 작은 타일·여러 환경 묶음을 SM 수만큼의 상주 블록이 순서표로 소화해 꼬리 지연과 재발사 비용을 없앤다
- 함정: SPACE_LEN=128 고정 — SM당 타일 128개 넘으면 잘림
- 함정: 모양이 바뀌면 표·텐서맵 재생성 필요(코드는 assert로 막음)

```
createHilbert(CEIL_DIV(M, BM*CLUSTER_M), CEIL_DIV(N, BN*CLUSTER_N), NUM_SM/CLUSTER_M/CLUSTER_N, space);
kernel<<<NUM_SM, NUM_THREADS, sMemSize>>>(M, N, K, d_tma_map_C, d_tma_map_A, d_tma_map_B, _dspace);
```

### [thinking-machines-lab/batch_invariant_ops](../../analyses/thinking-machines-lab__batch_invariant_ops.md)

- 근거: [batch_invariant_ops/batch_invariant_ops.py · _compute_pid / matmul_kernel_persistent](https://github.com/thinking-machines-lab/batch_invariant_ops/blob/f22b1fbe534b1fe045080f44a970a441caaf3c4f/batch_invariant_ops/batch_invariant_ops.py)
- 학습에 쓰는 법: 타일 순서를 고정해 결정성과 L2 재사용을 함께.

