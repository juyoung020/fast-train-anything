# tensorflow/tflite-micro 분석

## 개요
MCU용 TFLite 인터프리터. 동적 할당 없이 사용자가 준 하나의 바이트 배열(tensor arena) 안에서 모든 것을 배치. 커밋 `dfa2fe5`.

## 속도 주장
없음.

## 기법
1. **Greedy 메모리 플래너** (`memory_planner/greedy_memory_planner.cc::CalculateOffsetsIfNeeded`). 버퍼마다 (크기, 처음 사용, 마지막 사용). 오프라인 오프셋 있는 것 먼저, 나머지는 크기 내림차순으로 동시에 살아 있는 버퍼 사이 첫 간격에 넣음. 큰 것부터 넣어 작은 것이 간격을 쪼개지 않게.
2. **오프라인 계획** (`docs/offline_memory_plan.md`). 호스트 도구가 계산한 오프셋을 메타데이터 또는 C 구조체로. 쓰면 GreedyMemoryPlanner 심볼이 빠져 바이너리도 작아짐.
3. **head/temporary/tail arena** (`docs/memory_management.md`). 영구 할당은 위쪽 끝에서 아래로, 공유 활성은 아래 끝 한 덩어리.
4. **최적화 병합 규칙** (`docs/optimized_kernel_implementations.md`). 벤치 없는 최적화는 거절, 참조 커널은 일부러 느리게 단순.

## 검증·측정
최적화 커널이 참조 커널 테스트 공유. RecordingMicroAllocator로 구역별 사용량 기록.

## 출처
- https://github.com/tensorflow/tflite-micro/blob/dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1/tensorflow/lite/micro/memory_planner/greedy_memory_planner.cc
- https://github.com/tensorflow/tflite-micro/blob/dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1/tensorflow/lite/micro/memory_planner/greedy_memory_planner.h
- https://github.com/tensorflow/tflite-micro/blob/dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1/docs/memory_management.md
- https://github.com/tensorflow/tflite-micro/blob/dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1/docs/offline_memory_plan.md
- https://github.com/tensorflow/tflite-micro/blob/dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1/docs/optimized_kernel_implementations.md
