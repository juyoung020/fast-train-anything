# Reserve contiguous shared ring-buffer slots with one atomicAdd, checking only last-slot availability (`atomic-ring-slot-reservation`)

- Category: `memory-layout`
- Bottleneck: `host-sync`, `latency-bound`
- Repositories: 1

Also known as: Reserve contiguous shared ring-buffer slots with one atomicAdd and check only the last slot's availability

## Cases

### [NVIDIA/nvshmem](../../analyses/NVIDIA__nvshmem.md)

- Evidence: [src/include/non_abi/device/pt-to-pt/ibgda_device.cuh · ibgda_reserve_wqe_slots / ibgda_reserve_ibuf_slots](https://github.com/NVIDIA/nvshmem/blob/213046a97553aec744ec41caa7b1eb77dfba806b/src/include/non_abi/device/pt-to-pt/ibgda_device.cuh)
- Use in training: Appends to GPU replay and experience buffers reserve a range with atomicAdd and use the narrowest-scope atomics
- Pitfalls: For queues not shared across CTAs, use atomicAdd_block (block scope), a cheaper atomic
- Pitfalls: Index is masked with & (cnt-1) for power-of-two sizes

```
if (is_qp_shared_among_ctas)
    wqe_idx = atomicAdd((unsigned long long int *)&mvars->tx_wq.resv_head, num_wqes);
else
    wqe_idx = atomicAdd_block((unsigned long long int *)&mvars->tx_wq.resv_head, num_wqes);
// If last slot is available, all prior slots are also available.
ibgda_wait_for_slot_availability(qp, wqe_idx + num_wqes);
```

