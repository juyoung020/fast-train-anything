# Reduce in memory-hierarchy order: thread (registers) -> warp shuffle -> block (smem) -> cluster (DSMEM, st.async+mbarrier) (`hierarchical-reduction-cluster-dsmem`)

- Category: `thread-sync-reduction`
- Bottleneck: `low-occupancy`, `memory-bandwidth`, `memory-roundtrip`
- Repositories: 1

Also known as: Reduce in memory-hierarchy order - thread (registers) -> warp shuffle -> block (smem) -> cluster (DSMEM, st.async+mbarrier)

## Cases

### [Dao-AILab/quack](../../analyses/Dao-AILab__quack.md)

- Evidence: [media/2025-07-10-membound-sol.md · Hardware-aware reduction strategy / cluster_reduce](https://github.com/Dao-AILab/quack/blob/867ed5d9e229ccf99dcb9686a6c4e6675e1af0de/media/2025-07-10-membound-sol.md), [quack/reduce.py · cluster_reduce](https://github.com/Dao-AILab/quack/blob/867ed5d9e229ccf99dcb9686a6c4e6675e1af0de/quack/reduce.py)
- Effect: claim: Sustains about 3 TB/s (90% of rated) for reduction dim 4k and up; source: media/2025-07-10-membound-sol.md; conditions: H100
- Use in training: Handle very long row reductions (large action spaces/vocabularies, long time series) as one row = one cluster, finishing without HBM reloads
- Pitfalls: After initializing the cluster receive-buffer mbarrier, a fence and cluster sync must come first for safe remote writes

```
# mapa.shared::cluster.u32 - converts my smem pointer to a neighboring cluster block's smem address
"st.async.shared::cluster.mbarrier::complete_tx::bytes.f32 [$0], $1, [$2];"
if lane_idx < cluster_n: store_shared_remote(warp_val, reduction_buffer[...], mbar_ptr, peer_cta_rank_in_cluster=lane_idx)
cute.arch.mbarrier_wait(mbar_ptr, phase=0)
```

