# 작업 스레드를 지정 CPU(없으면 GPU 에 가까운 nvmlDeviceGetCpuAffinity)에 고정 (`thread-affinity-pinning`)

- 분류: `cpu-parallel`
- 병목: `cache-miss`, `memory-bandwidth`, `thread-oversubscription`
- 사용 저장소: 3개

다른 이름: CPU 토폴로지(캐시 공유 그룹)를 읽어 작업자를 그룹에 배치하고 constructive_sharing_mask 로 캐시 공유 이웃끼리 일을 나눔 / 워커 스레드 코어 고정 + NUMA 노드별 프로세스 분할 / 작업 스레드를 지정 CPU(없으면 GPU 에 가까운 nvmlDeviceGetCpuAffinity)에 고정

## 사례

### [NVIDIA/DALI](../../analyses/NVIDIA__DALI.md)

- 근거: [docs/advanced_topics_performance_tuning.rst · Thread Affinity (DALI_AFFINITY_MASK)](https://github.com/NVIDIA/DALI/blob/f0763b404c0dcc223d2e4c23c298ee9b489251f0/docs/advanced_topics_performance_tuning.rst), [dali/pipeline/util/thread_pool.cc · ThreadPool](https://github.com/NVIDIA/DALI/blob/f0763b404c0dcc223d2e4c23c298ee9b489251f0/dali/pipeline/util/thread_pool.cc)
- 학습에 쓰는 법: 데이터 로더·env 작업 스레드를 GPU NUMA 노드 코어에 고정하고 수를 코어 수 이하로

### [iree-org/iree](../../analyses/iree-org__iree.md)

- 근거: [runtime/src/iree/task/topology.c · iree_task_topology_initialize](https://github.com/iree-org/iree/blob/d7527a5cff72bee3e268349bf6a2d6a28a01e428/runtime/src/iree/task/topology.c), [runtime/src/iree/task/worker.c · constructive_sharing_mask](https://github.com/iree-org/iree/blob/d7527a5cff72bee3e268349bf6a2d6a28a01e428/runtime/src/iree/task/worker.c)
- 학습에 쓰는 법: 환경 워커를 L2/L3 공유 그룹 단위로 배치해 같은 데이터를 보는 스레드가 캐시를 공유하게

### [sail-sg/envpool](../../analyses/sail-sg__envpool.md)

- 근거: [envpool/core/async_envpool.h · AsyncEnvPool ctor (thread_affinity_offset, pthread_setaffinity_np)](https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/envpool/core/async_envpool.h), [benchmark/numa_test.sh · numactl --cpunodebind=$i --membind=$i](https://github.com/sail-sg/envpool/blob/078521c4500ba85ea0c46e85e4e0eab6a803823e/benchmark/numa_test.sh)
- 효과: claim: 256코어 Atari async 891,286 → numa+async 1,069,922 FPS; source: README.md; conditions: DGX-A100
- 학습에 쓰는 법: 다중 소켓 서버에서는 소켓마다 학습 프로세스·환경 풀을 하나씩 띄워 원격 메모리 접근을 없앤다
- 함정: 리눅스 전용(#ifdef __linux__)

```
std::size_t cid = (thread_affinity_offset + tid) % processor_count;
CPU_SET(cid, &cpuset);
pthread_setaffinity_np(workers_[tid].native_handle(), sizeof(cpu_set_t), &cpuset);
```

