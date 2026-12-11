# 워프 전체가 같은 목적지면 __match_all_sync 로 확인 후 리더 하나가 대표로 요청 발행 (`warp-coalesced-requests`)

- 분류: `divergence`
- 병목: `instruction-throughput`, `latency-bound`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/nvshmem](../../analyses/NVIDIA__nvshmem.md)

- 근거: [src/include/non_abi/device/pt-to-pt/ibgda_device.cuh · ibgda_can_coalesce_warp_pe / ibgda_rma_thread](https://github.com/NVIDIA/nvshmem/blob/213046a97553aec744ec41caa7b1eb77dfba806b/src/include/non_abi/device/pt-to-pt/ibgda_device.cuh)
- 학습에 쓰는 법: 커널 안 원자 연산·전역 카운터 갱신은 워프 집계 후 리더 한 번(warp-aggregated atomics)으로
- 함정: 활성 마스크가 전체 워프가 아니면 합치지 않음(분기 뒤 호출 주의)

```
__match_all_sync(amask, pe, &pred_same_pe);
...
if (my_tid == 0) qp = ibgda_get_qp(proxy_pe, &is_qp_shared_among_ctas, qp_index);
qp = (nvshmemi_ibgda_device_qp_t *)__shfl_sync(IBGDA_FULL_WARP, (uintptr_t)qp, 0);
```

