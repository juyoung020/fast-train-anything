# numactl --cpunodebind/--membind로 GPU 프로세스를 가까운 CPU 소켓·메모리에 고정해 GPU 큐잉 지연 편차 축소 (`numa-cpu-binding`)

- 분류: `thread-sync-reduction`
- 병목: `cache-miss`, `memory-bandwidth`, `straggler`, `tail-latency`, `thread-oversubscription`
- 사용 저장소: 2개

다른 이름: NUMA 노드별 서브 풀 — 스레드·메모리를 노드에 묶고(numa_bind, hwloc) 노드별 가중치 사본·작업 분배(NumaJobDistributor) / numactl --cpunodebind/--membind로 GPU 프로세스를 가까운 CPU 소켓·메모리에 고정해 GPU 큐잉 지연 편차 축소

## 사례

### [NVIDIA-NeMo/Megatron-Bridge](../../analyses/NVIDIA-NeMo__Megatron-Bridge.md)

- 근거: [docs/performance-guide.md · Bind CPU memory for GPU processes](https://github.com/NVIDIA-NeMo/Megatron-Bridge/blob/2e5d458814049b7b4d9bbd20ec1ce5955d70dda8/docs/performance-guide.md)
- 학습에 쓰는 법: 다중 GPU 노드에서 프로세스별 CPU·메모리 친화성 고정.

```
numactl --cpunodebind=$((SLURM_LOCALID/4)) --membind=$((SLURM_LOCALID/4)) <run script>
```

### [kvcache-ai/ktransformers](../../analyses/kvcache-ai__ktransformers.md)

- 근거: [kt-kernel/cpu_backend/worker_pool.h · set_to_numa, set_memory_to_numa, NumaJobDistributor](https://github.com/kvcache-ai/ktransformers/blob/48c983a37f7896a4f1956c0f6a2bc5963b32232f/kt-kernel/cpu_backend/worker_pool.h)
- 학습에 쓰는 법: 2소켓 서버에서 CPU 측 작업(환경·전처리·CPU 전문가)을 소켓마다 묶는다
- 함정: 노드 간 메모리 접근은 대역폭이 크게 떨어져 가중치를 노드마다 복제하면 메모리를 두 배 쓴다(추정)

```
inline void set_to_numa(int this_numa) {
  struct bitmask* mask = numa_bitmask_alloc(numa_num_configured_nodes());
  numa_bitmask_setbit(mask, this_numa);
  numa_bind(mask);
```

