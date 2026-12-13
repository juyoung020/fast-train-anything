# Expert-load allreduce via in-kernel NVSHMEM putmem_signal instead of torch.distributed (`gpu-initiated-rdma`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `host-sync`, `latency-bound`
- Repositories: 3

Also known as: GPU kernels issue RDMA puts and atomic signals directly without a CPU proxy (device-side communication API) / GPU threads write NIC work-queue entries (WQE) directly and ring the doorbell register (IBGDA) / Perform the expert-load allreduce in-kernel via NVSHMEM putmem_signal (inter-node) + NVLink system-scope atomic flags (intra-node) instead of torch.distributed, chained with cg::this_grid().sync()

## Cases

### [NVIDIA/nvshmem](../../analyses/NVIDIA__nvshmem.md)

- Evidence: [src/include/non_abi/device/pt-to-pt/ibgda_device.cuh · ibgda_post_send / ibgda_ring_db](https://github.com/NVIDIA/nvshmem/blob/213046a97553aec744ec41caa7b1eb77dfba806b/src/include/non_abi/device/pt-to-pt/ibgda_device.cuh)
- Use in training: In multi-node training, communication with many small messages (MoE, parameter server) uses GPU-initiated transfers to remove kernel boundaries
- Pitfalls: Two memory barriers before the doorbell - if the order breaks, the NIC reads a partially written WQE
- Pitfalls: Only the larger prod_idx rings via atomicMax, so even if several threads ring at once it takes effect once

```
old_prod_idx = atomicMax((unsigned long long int *)&mvars->tx_wq.prod_idx, new_prod_idx);
if (likely(new_prod_idx > old_prod_idx)) {
    IBGDA_MEMBAR();
    ibgda_update_dbr(qp, new_prod_idx);
    IBGDA_MEMBAR();
    ibgda_ring_db(qp, new_prod_idx);   // release store to the BlueFlame register
}
```

### [deepseek-ai/DeepEP](../../analyses/deepseek-ai__DeepEP.md)

- Evidence: [deep_ep/include/deep_ep/impls/ep/dispatch.cuh · gin.put / gin.put_value (comm::NCCLGin)](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/deep_ep/include/deep_ep/impls/ep/dispatch.cuh)
- Use in training: Communication whose size depends on data, like token routing, is sent directly by kernels without host round trips
- Pitfalls: RDMA requires Gin (NCCL 2.32.3+); the NVSHMEM backend was fully removed in V2.5
- Pitfalls: Warps act as channels and split QPs (get_qp_mode) — ordering guarantees depend on QP sharing mode

```
const auto gin = comm::NCCLGin(nccl_dev_comm, nccl_window, qp_idx, sharing_mode);
gin.put_value<team_t>(dst_rank_counter, static_cast<int64_t>(rank_count[i]), i, ...);
gin.put<team_t>(dst_ptr, src_ptr, kNumExpertsPerRank * sizeof(int64_t), i);
```

### [deepseek-ai/LPLB](../../analyses/deepseek-ai__LPLB.md)

- Evidence: [lplb/resources/csrc-tmpl/minilp.cu · kernel_solve (USE_NVSHMEM path: nvshmem_putmem_signal_nbi, workload_sig_intra fetch_add)](https://github.com/deepseek-ai/LPLB/blob/0490f79452f7ef277e814449600b1b1dd4c663b3/lplb/resources/csrc-tmpl/minilp.cu)
- Use in training: When gathering small stats (loads, counts) every step, use in-kernel remote writes + flags instead of NCCL calls to remove launch and sync cost.
- Pitfalls: Only thread 0 of block 0 issues remote puts to limit IBRC message count; issuing from many threads explodes message count.

```
nvshmem_putmem_signal_nbi(&workload_buf_inter[self_node * n_experts], ...,
    NVSHMEM_SIGNAL_ADD, nvshmem_team_translate_pe(internode_team, remote_node, NVSHMEM_TEAM_WORLD));
for (int i = 0; i < node_size; ++i)
  workload_sig_intra[i]->fetch_add(1, cuda::std::memory_order_release);
```

