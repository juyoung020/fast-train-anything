# 단일 arena를 head(비영구)·temporary(범위)·tail(영구) 세 구역으로 — 런타임 malloc 없음 (`arena-allocator-no-malloc-hotpath`)

- 분류: `memory-layout`
- 병목: `memory-capacity`, `memory-roundtrip`, `tail-latency`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: 다형 할당자 아레나(ArenaMatrix, mimalloc) + 핫패스 Eigen malloc 금지 매크로 / 단일 arena를 head(비영구)·temporary(범위)·tail(영구) 세 구역으로 — 런타임 malloc 없음

## 사례

### [Simple-Robotics/aligator](../../analyses/Simple-Robotics__aligator.md)

- 근거: [include/aligator/core/arena-matrix.hpp · ArenaMatrix](https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/include/aligator/core/arena-matrix.hpp), [include/aligator/core/mimalloc-resource.hpp · mimalloc_resource](https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/include/aligator/core/mimalloc-resource.hpp), [include/aligator/math.hpp · ALIGATOR_NOMALLOC_SCOPED](https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/include/aligator/math.hpp), [tests/nomalloc.cpp · TEST_CASE("scoped")](https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/tests/nomalloc.cpp)
- 학습에 쓰는 법: 학습 스텝 핫루프에 할당 금지 구역을 걸어 테스트에서 동적 할당을 잡아내면 꼬리 지연과 할당 비용을 없앨 수 있다
- 함정: 디버그 빌드에서만 Eigen 할당 검사가 켜지는 매크로라 릴리스에선 보증이 없다(추정)

```
bool ParallelRiccatiSolver<Scalar>::forward(...) const {
  ALIGATOR_NOMALLOC_SCOPED;
  ALIGATOR_TRACY_ZONE_SCOPED_N("parallel_forward");
```

### [tensorflow/tflite-micro](../../analyses/tensorflow__tflite-micro.md)

- 근거: [docs/memory_management.md · Tensor Arena](https://github.com/tensorflow/tflite-micro/blob/dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1/docs/memory_management.md), [tensorflow/lite/micro/arena_allocator/single_arena_buffer_allocator.cc · SingleArenaBufferAllocator](https://github.com/tensorflow/tflite-micro/blob/dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1/tensorflow/lite/micro/arena_allocator/single_arena_buffer_allocator.cc)
- 학습에 쓰는 법: 학습 버퍼를 수명별 세 구역으로 나눠 단편화 없이 재사용
- 함정: RecordingMicroAllocator로 구역별 실제 사용량을 기록해 arena 크기를 맞춰야 낭비가 없음

```
|  HEAD  |<--  TEMPORARY    -->|                    TAIL                       |
* Lowest Address                                               Highest Address *
```

