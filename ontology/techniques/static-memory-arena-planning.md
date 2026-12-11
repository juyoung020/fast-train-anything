# 실행 전 수명 기반으로 모든 중간 텐서 오프셋을 한 덩어리 arena에 배치(지연 할당) (`static-memory-arena-planning`)

- 분류: `memory-saving`
- 병목: `memory-capacity`, `memory-roundtrip`
- 사용 저장소: 3개 · 씨앗 목록에 없는 새 기법

다른 이름: 네트워크 전체 위상 기반 메모리 스케줄(in-place 연산은 같은 버퍼 인덱스)과 피크 계산 / 버퍼 수명 구간 + 크기 내림차순 greedy first-fit 간격 배치로 arena 크기 최소화 / 실행 전 수명 기반으로 모든 중간 텐서 오프셋을 한 덩어리 arena에 배치(지연 할당)

## 사례

### [alibaba/MNN](../../analyses/alibaba__MNN.md)

- 근거: [source/core/BufferAllocator.cpp · DeferBufferAllocator::compute / apply / fuse_to_left](https://github.com/alibaba/MNN/blob/052fca7c26dc63138d83aabf77a94a99e4f4f4ae/source/core/BufferAllocator.cpp)
- 학습에 쓰는 법: 학습 스텝의 임시 버퍼를 매 스텝 할당하지 말고 처음 한 번 수명 분석으로 arena 오프셋 고정
- 함정: 형상이 바뀌면(resize) 오프셋을 다시 계산해야 함 — 동적 형상에선 재계획 비용

```
auto chunk = mHead;
while (chunk) {
    chunk->offset = mTotalSize;
    visiChildren(chunk);
    mTotalSize += chunk->size;
    chunk = chunk->right;
}
return apply();   // 한 번 realloc 후 텐서마다 base+offset 지정
```

### [mit-han-lab/tinyengine](../../analyses/mit-han-lab__tinyengine.md)

- 근거: [code_generator/GeneralMemoryScheduler.py · GeneralMemoryScheduler.allocateMemory](https://github.com/mit-han-lab/tinyengine/blob/47bb283ce9d7e33c6fea623b3792726046dc9cfa/code_generator/GeneralMemoryScheduler.py)
- 학습에 쓰는 법: 한 스텝의 모든 버퍼를 코드 생성 시 배치하고 피크 메모리를 미리 출력

```
# assign the same graph index for inplace operations
self.peakmem = (
    self.allocator.get_peak() + self.buffers["im2col"] + self.buffers["kernel"]
)
```

### [tensorflow/tflite-micro](../../analyses/tensorflow__tflite-micro.md)

- 근거: [tensorflow/lite/micro/memory_planner/greedy_memory_planner.cc · GreedyMemoryPlanner::CalculateOffsetsIfNeeded](https://github.com/tensorflow/tflite-micro/blob/dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1/tensorflow/lite/micro/memory_planner/greedy_memory_planner.cc), [tensorflow/lite/micro/memory_planner/greedy_memory_planner.h · GreedyMemoryPlanner](https://github.com/tensorflow/tflite-micro/blob/dfa2fe57c3cb6bb3460dac5e3d001176349ae8f1/tensorflow/lite/micro/memory_planner/greedy_memory_planner.h)
- 학습에 쓰는 법: GPU 학습 스텝의 임시 버퍼 수명을 한 번 분석해 하나의 큰 버퍼 안 오프셋으로 고정, 매 스텝 할당 0
- 함정: 정렬이 naive라 버퍼 수백 개면 계획 시간이 길어짐(주석)
- 함정: 최적 배치는 NP-완전 — greedy는 근사

```
//  - The buffers are sorted in descending order of size.
//  - The largest buffer is placed at offset zero.
//  - The other buffers that need to be in memory at the same time are found.
//  - The first gap between simultaneously active buffers that the current
//    buffer fits into will be used.
//  - If no large-enough gap is found, place after the last simultaneously active buffer.
```

