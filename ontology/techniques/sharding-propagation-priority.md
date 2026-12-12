# 분할 전파를 중첩 루프 계층(사용자 우선순위 반복 → 연산 우선순위(원소별·reshape 먼저 (`sharding-propagation-priority`)

- 분류: `parallelism-model`
- 병목: `communication`, `developer-time`, `memory-capacity`
- 사용 저장소: 1개

다른 이름: 분할 전파를 중첩 루프 계층(사용자 우선순위 반복 → 연산 우선순위(원소별·reshape 먼저, dot·reduce 나중) → 충돌 해소 공격적 전파 → 무충돌 기본 전파)으로 진행

## 사례

### [openxla/shardy](../../analyses/openxla__shardy.md)

- 근거: [docs/propagation.md · Conflict resolution hierarchy](https://github.com/openxla/shardy/blob/0d92e32d7e3eb2101665383d2f8ece50e4107050/docs/propagation.md), [shardy/dialect/sdy/transforms/propagation/aggressive_propagation.cc · AggressivePropagationPass](https://github.com/openxla/shardy/blob/0d92e32d7e3eb2101665383d2f8ece50e4107050/shardy/dialect/sdy/transforms/propagation/aggressive_propagation.cc)
- 학습에 쓰는 법: 배치 병렬 → 텐서 병렬 → ZeRO 순으로 우선순위를 줘 점진적으로 분할을 늘리며 통신·메모리 변화를 확인
- 함정: 공격적 전파는 메모리를 줄이지만 통신을 늘릴 수 있음

```
at iteration `i` we propagate all dimension shardings that have priority `<=i`
The "pass-through" operations (e.g., element-wise operations and reshape) have the highest priority,
while operations with shape transformation (e.g., dot and reduce) have lower priority.
Higher aggressiveness can reduce the memory footprint at the cost of potential communication.
```

