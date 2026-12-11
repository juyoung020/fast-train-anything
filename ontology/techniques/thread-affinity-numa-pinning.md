# 워커 스레드 코어 고정 + NUMA 노드별 프로세스 분할 (`thread-affinity-numa-pinning`)

- 분류: `cpu-parallel`
- 병목: `cache-miss`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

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

