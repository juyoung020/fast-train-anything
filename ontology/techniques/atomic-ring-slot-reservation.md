# 공유 링 버퍼 슬롯을 atomicAdd 한 번으로 연속 예약, 마지막 슬롯 가용만 확인 (`atomic-ring-slot-reservation`)

- 분류: `memory-layout`
- 병목: `host-sync`, `latency-bound`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/nvshmem](../../analyses/NVIDIA__nvshmem.md)

- 근거: [src/include/non_abi/device/pt-to-pt/ibgda_device.cuh · ibgda_reserve_wqe_slots / ibgda_reserve_ibuf_slots](https://github.com/NVIDIA/nvshmem/blob/213046a97553aec744ec41caa7b1eb77dfba806b/src/include/non_abi/device/pt-to-pt/ibgda_device.cuh)
- 학습에 쓰는 법: GPU 리플레이·경험 버퍼 append 는 atomicAdd 로 구간을 예약하고 범위 원자 연산을 최소 범위로
- 함정: CTA 끼리 공유하지 않는 큐는 atomicAdd_block(블록 범위)로 더 싼 원자 연산
- 함정: 인덱스는 2의 거듭제곱 크기로 & (cnt-1) 마스크

```
if (is_qp_shared_among_ctas)
    wqe_idx = atomicAdd((unsigned long long int *)&mvars->tx_wq.resv_head, num_wqes);
else
    wqe_idx = atomicAdd_block((unsigned long long int *)&mvars->tx_wq.resv_head, num_wqes);
// If last slot is available, all prior slots are also available.
ibgda_wait_for_slot_availability(qp, wqe_idx + num_wqes);
```

