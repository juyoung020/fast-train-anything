# 지속형 메가커널 + 장치 태스크 그래프 스케줄러 (`persistent-megakernel-taskgraph`)

- 분류: `kernel-structure`
- 병목: `host-sync`, `launch-overhead`, `low-occupancy`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [shacklettbp/madrona](../../analyses/shacklettbp__madrona.md)

- 근거: [src/mw/device/megakernel_impl.inl · megakernelImpl](https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/device/megakernel_impl.inl), [src/mw/device/taskgraph.cpp · TaskGraph::getWork](https://github.com/shacklettbp/madrona/blob/86457089d677d94e2826613c8ba62d180b50ab41/src/mw/device/taskgraph.cpp)
- 학습에 쓰는 법: 환경 스텝의 수십 개 작은 단계를 커널 수십 번 대신 launch 1번으로, 노드 사이 의존은 장치 원자 카운터로
- 함정: 모든 시스템이 한 커널이라 가장 레지스터를 많이 쓰는 시스템이 전체 occupancy를 정함
- 함정: 노드 사이에는 전역 진행(cur_node_idx_) 대기가 있어 짧은 노드가 많으면 스핀(__nanosleep) 낭비

```
while (true) {
  WorkerState s = taskgraph.getWork(&node_data,&func_id,&node_id,&off);
  if (s == Exit) break;
  if (s == Loop) { __nanosleep(0); continue; }
  if (s == Run) dispatch(func_id, node_data, off);   // switch(func_id)
  taskgraph.finishWork(lane_executed);
}
```

