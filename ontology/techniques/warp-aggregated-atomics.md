# 워프 대표 1스레드가 atomic으로 작업 묶음을 받고 shfl로 나눔 (`warp-aggregated-atomics`)

- 분류: `thread-sync-reduction`
- 병목: `instruction-throughput`, `load-imbalance`, `lock-contention`
- 사용 저장소: 2개

다른 이름: coalesced_threads() 로 활성 스레드를 모아 대표 하나만 atomicAdd(size) 후 shfl 로 기준값 배포 — 원자연산 수를 워프당 1회로 / 워프 대표 1스레드가 atomic으로 작업 묶음을 받고 shfl로 나눔

## 사례

### [NVIDIA/cuda-samples](../../analyses/NVIDIA__cuda-samples.md)

- 근거: [cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu · atomicAggInc](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu)
- 학습에 쓰는 법: 스트림 압축·가변 길이 출력 버퍼 인덱스 할당(리플레이 버퍼·희소 수집)에서 경합 감소

```
cg::coalesced_group active = cg::coalesced_threads();
if (active.thread_rank() == 0) res = atomicAdd(counter, active.size());
res = active.shfl(res, 0);
return res + active.thread_rank();
```

### [shacklettbp/madrona](../../analyses/shacklettbp__madrona.md)

- 근거: [src/mw/device/taskgraph.cpp · TaskGraph::getWork](https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/device/taskgraph.cpp)
- 학습에 쓰는 법: 동적 개수 작업(살아있는 에이전트, 접촉 쌍)을 원자 연산 32배 적게 분배
- 함정: 호출당 스레드 수가 32보다 크면 블록 단위로 바꿔 __syncthreads 두 번이 필요

```
if (lane_idx == 0)
  base_offset = cur_node->curOffset.fetch_add_relaxed(32 / num_threads_per_invocation);
base_offset = __shfl_sync(mwGPU::allActive, base_offset, 0);
int32_t thread_offset = base_offset + lane_idx / num_threads_per_invocation;
```

