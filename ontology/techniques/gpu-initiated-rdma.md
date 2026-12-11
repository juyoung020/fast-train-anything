# GPU 스레드가 NIC 작업 큐 항목(WQE)을 직접 쓰고 도어벨 레지스터를 울림(IBGDA) (`gpu-initiated-rdma`)

- 분류: `communication-overlap`
- 병목: `communication`, `host-sync`, `latency-bound`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: CPU 프록시 없이 GPU 커널이 직접 RDMA put·원자 신호를 발행(장치측 통신 API) / GPU 스레드가 NIC 작업 큐 항목(WQE)을 직접 쓰고 도어벨 레지스터를 울림(IBGDA)

## 사례

### [NVIDIA/nvshmem](../../analyses/NVIDIA__nvshmem.md)

- 근거: [src/include/non_abi/device/pt-to-pt/ibgda_device.cuh · ibgda_post_send / ibgda_ring_db](https://github.com/NVIDIA/nvshmem/blob/213046a97553aec744ec41caa7b1eb77dfba806b/src/include/non_abi/device/pt-to-pt/ibgda_device.cuh)
- 학습에 쓰는 법: 다중 노드 학습에서 작은 메시지가 많은 통신(MoE·파라미터 서버)은 GPU 주도 전송으로 커널 경계를 없앤다
- 함정: 도어벨 전에 메모리 장벽 두 번 — 순서 깨지면 NIC 가 덜 쓴 WQE 를 읽음
- 함정: atomicMax 로 더 큰 prod_idx 만 울려 여러 스레드가 동시에 울려도 한 번만 반영

```
old_prod_idx = atomicMax((unsigned long long int *)&mvars->tx_wq.prod_idx, new_prod_idx);
if (likely(new_prod_idx > old_prod_idx)) {
    IBGDA_MEMBAR();
    ibgda_update_dbr(qp, new_prod_idx);
    IBGDA_MEMBAR();
    ibgda_ring_db(qp, new_prod_idx);   // BlueFlame 레지스터에 release 저장
}
```

### [deepseek-ai/DeepEP](../../analyses/deepseek-ai__DeepEP.md)

- 근거: [deep_ep/include/deep_ep/impls/ep/dispatch.cuh · gin.put / gin.put_value (comm::NCCLGin)](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/deep_ep/include/deep_ep/impls/ep/dispatch.cuh)
- 학습에 쓰는 법: 토큰 라우팅처럼 크기가 데이터에 따라 바뀌는 통신은 호스트 왕복 없이 커널이 직접 보낸다
- 함정: RDMA 는 Gin(NCCL 2.32.3+) 필요, NVSHMEM 백엔드는 V2.5 에서 완전히 제거됨
- 함정: 워프를 채널로 보고 QP 를 나눠 씀(get_qp_mode) — QP 공유 모드에 따라 순서 보장이 달라짐

```
const auto gin = comm::NCCLGin(nccl_dev_comm, nccl_window, qp_idx, sharing_mode);
gin.put_value<team_t>(dst_rank_counter, static_cast<int64_t>(rank_count[i]), i, ...);
gin.put<team_t>(dst_ptr, src_ptr, kNumExpertsPerRank * sizeof(int64_t), i);
```

