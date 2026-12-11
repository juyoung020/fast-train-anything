# 호스트에서 계산한 텐서 오프셋을 모델 메타데이터·C 구조체로 넣어 런타임 플래너 제거 (`offline-memory-plan`)

- 분류: `memory-saving`
- 병목: `developer-time`, `memory-capacity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [tensorflow/tflite-micro](../../analyses/tensorflow__tflite-micro.md)

- 근거: [docs/offline_memory_plan.md · NonPersistentMemoryPlannerShim](https://github.com/tensorflow/tflite-micro/blob/dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1/docs/offline_memory_plan.md), [docs/memory_management.md · Offline planned tensor allocations](https://github.com/tensorflow/tflite-micro/blob/dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1/docs/memory_management.md)
- 학습에 쓰는 법: 고정 형상 롤아웃 버퍼 배치를 빌드 시 계산해 바이너리에 박는다
- 함정: 실험 기능 — 모델 그래프가 바뀌면 계획을 다시 만들어야 함

```
For each non-constant tensor ... a byte offset to the start of the head section
of the memory arena is given. -1 indicates that the tensor will be allocated at
runtime by the GreedyMemoryPlanner. The offline plan is permitted to overlap buffers
```

