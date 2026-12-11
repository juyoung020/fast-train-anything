# 리덕션을 메모리 계층 순서대로 — 스레드(레지스터)→워프 셔플→블록(smem)→클러스터(DSMEM, st.async+mbarrier) (`hierarchical-reduction-cluster-dsmem`)

- 분류: `thread-sync-reduction`
- 병목: `low-occupancy`, `memory-bandwidth`, `memory-roundtrip`
- 사용 저장소: 1개

## 사례

### [Dao-AILab/quack](../../analyses/Dao-AILab__quack.md)

- 근거: [media/2025-07-10-membound-sol.md · Hardware-aware reduction strategy / cluster_reduce](https://github.com/Dao-AILab/quack/blob/867ed5d9e229ccf99dcb9686a6c4e6675e1af0de/media/2025-07-10-membound-sol.md), [quack/reduce.py · cluster_reduce](https://github.com/Dao-AILab/quack/blob/867ed5d9e229ccf99dcb9686a6c4e6675e1af0de/quack/reduce.py)
- 효과: claim: reduction dim 4k 이상에서 약 3 TB/s(정격 90%) 유지; source: media/2025-07-10-membound-sol.md; conditions: H100
- 학습에 쓰는 법: 아주 긴 행(큰 행동·어휘, 긴 시계열) 리덕션을 한 행 = 클러스터로 처리해 HBM 재로드 없이 끝냄
- 함정: 클러스터 수신 버퍼 mbarrier 초기화 후 fence 와 클러스터 동기화가 먼저 되어야 원격 쓰기 안전

```
# mapa.shared::cluster.u32 — 내 smem 포인터를 클러스터 이웃 블록 smem 주소로 변환
"st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [$0], $1, [$2];"
if lane_idx < cluster_n: store_shared_remote(warp_val, reduction_buffer[...], mbar_ptr, peer_cta_rank_in_cluster=lane_idx)
cute.arch.mbarrier_wait(mbar_ptr, phase=0)
```

