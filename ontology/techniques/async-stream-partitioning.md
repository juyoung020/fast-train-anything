# 그래프를 장치 실행 구간(partition)으로 묶고 서로 독립인 구간을 동시 실행(타임라인 펜스로만 동기화)하도록 스트림 스케줄 (`async-stream-partitioning`)

- 분류: `launch-sync`
- 병목: `gpu-idle`, `host-sync`, `launch-overhead`
- 사용 저장소: 1개

## 사례

### [iree-org/iree](../../analyses/iree-org__iree.md)

- 근거: [compiler/src/iree/compiler/Dialect/Stream/Transforms/ScheduleExecution.cpp · ScheduleExecutionPass](https://github.com/iree-org/iree/blob/d7527a5cff72bee3e268349bf6a2d6a28a01e428/compiler/src/iree/compiler/Dialect/Stream/Transforms/ScheduleExecution.cpp), [compiler/src/iree/compiler/Dialect/Stream/Transforms/ScheduleConcurrency.cpp · ScheduleConcurrencyPass](https://github.com/iree-org/iree/blob/d7527a5cff72bee3e268349bf6a2d6a28a01e428/compiler/src/iree/compiler/Dialect/Stream/Transforms/ScheduleConcurrency.cpp)
- 학습에 쓰는 법: 학습 스텝의 독립 단계(환경 스텝·리플레이 샘플·로깅 축소)를 별도 스트림/큐에 올리고 이벤트로만 묶어 GPU 유휴를 없앤다

```
// Incremental builder for a partitioned region of executable work.
// Must be constructed in a topological order of all partitions.
```

