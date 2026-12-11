# SM 수만큼 지속 CTA 를 띄우고 타일 스케줄러가 출력 타일을 순회 배정(클러스터·래스터 스위즐) (`persistent-tile-scheduler`)

- 분류: `kernel-structure`
- 병목: `cache-miss`, `launch-overhead`, `load-imbalance`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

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

