# When the whole warp targets the same destination, confirm with __match_all_sync and let one leader issue the request (`warp-coalesced-requests`)

- Category: `divergence`
- Bottleneck: `instruction-throughput`, `latency-bound`
- Repositories: 1

Also known as: If the whole warp has the same destination, confirm with __match_all_sync and let one leader issue the request on behalf of all

## Cases

### [NVIDIA/nvshmem](../../analyses/NVIDIA__nvshmem.md)

- Evidence: [src/include/non_abi/device/pt-to-pt/ibgda_device.cuh · ibgda_can_coalesce_warp_pe / ibgda_rma_thread](https://github.com/NVIDIA/nvshmem/blob/213046a97553aec744ec41caa7b1eb77dfba806b/src/include/non_abi/device/pt-to-pt/ibgda_device.cuh)
- Use in training: For in-kernel atomics and global counter updates, use warp aggregation then one leader call (warp-aggregated atomics)
- Pitfalls: No merging when the active mask is not the full warp (beware of calls after a branch)

```
__match_all_sync(amask, pe, &pred_same_pe);
...
if (my_tid == 0) qp = ibgda_get_qp(proxy_pe, &is_qp_shared_among_ctas, qp_index);
qp = (nvshmemi_ibgda_device_qp_t *)__shfl_sync(IBGDA_FULL_WARP, (uintptr_t)qp, 0);
```

