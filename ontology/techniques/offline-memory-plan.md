# 호스트에서 계산한 텐서 오프셋을 모델 메타데이터·C 구조체로 넣어 런타임 플래너 제거 (`offline-memory-plan`)

- 분류: `memory-saving`
- 병목: `developer-time`, `launch-overhead`, `memory-capacity`
- 사용 저장소: 2개

다른 이름: 컴파일 시 정적 블록 메모리 계획(StaticPlanBlockMemory)·전역 버퍼 할당 끌어올리기·마지막 사용 후 해제 / 호스트에서 계산한 텐서 오프셋을 모델 메타데이터·C 구조체로 넣어 런타임 플래너 제거

## 사례

### [mlc-ai/mlc-llm](../../analyses/mlc-ai__mlc-llm.md)

- 근거: [python/mlc_llm/compiler_pass/pipeline.py · StaticPlanBlockMemory, LiftTIRGlobalBufferAlloc, KillAfterLastUse](https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/python/mlc_llm/compiler_pass/pipeline.py), [python/mlc_llm/compiler_pass/estimate_memory_usage.py · AttachMetadataWithMemoryUsage](https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/python/mlc_llm/compiler_pass/estimate_memory_usage.py)
- 학습에 쓰는 법: 스텝 루프의 중간 버퍼를 컴파일 시 계획해 매 스텝 할당을 없애고 CUDA Graph 녹화가 가능하게 한다
- 함정: 동적 형태는 상한(심볼 범위)을 알아야 정적 계획 가능

### [tensorflow/tflite-micro](../../analyses/tensorflow__tflite-micro.md)

- 근거: [docs/offline_memory_plan.md · NonPersistentMemoryPlannerShim](https://github.com/tensorflow/tflite-micro/blob/dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1/docs/offline_memory_plan.md), [docs/memory_management.md · Offline planned tensor allocations](https://github.com/tensorflow/tflite-micro/blob/dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1/docs/memory_management.md)
- 학습에 쓰는 법: 고정 형상 롤아웃 버퍼 배치를 빌드 시 계산해 바이너리에 박는다
- 함정: 실험 기능 — 모델 그래프가 바뀌면 계획을 다시 만들어야 함

```
For each non-constant tensor ... a byte offset to the start of the head section
of the memory arena is given. -1 indicates that the tensor will be allocated at
runtime by the GreedyMemoryPlanner. The offline plan is permitted to overlap buffers
```

