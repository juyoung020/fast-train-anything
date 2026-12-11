# 워프 대표 1스레드가 atomic으로 작업 묶음을 받고 shfl로 나눔 (`warp-aggregated-work-claim`)

- 분류: `kernel-structure`
- 병목: `instruction-throughput`, `load-imbalance`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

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

