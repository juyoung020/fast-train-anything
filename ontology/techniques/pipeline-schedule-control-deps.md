# 파이프라인 병렬 조각(fragment)에 '먼저 실행해야 함' 비교자로 제어 의존을 넣고 위상 정렬로 1F1B 등 스케줄을 구현, 이후 제어 의존 제거 (`pipeline-schedule-control-deps`)

- 분류: `parallelism-model`
- 병목: `activation-memory`, `gpu-idle`
- 사용 저장소: 1개

## 사례

### [openxla/shardy](../../analyses/openxla__shardy.md)

- 근거: [docs/mpmd/mpmd_optimize_passes.md · -mpmd-pipeline-scheduler / -mpmd-rule-based-schedule](https://github.com/openxla/shardy/blob/0d92e32d7e3eb2101665383d2f8ece50e4107050/docs/mpmd/mpmd_optimize_passes.md)
- 학습에 쓰는 법: 파이프라인 병렬 스케줄을 컴파일러 그래프 순서 문제로 표현해 버블을 줄인다
- 함정: 규칙이 순환 의존을 만들면 실패

```
For each fragment `f1` that must be scheduled before `f2`, the scheduler
pass creates a control-dependency from `f1` to `f2`. Then, it applies a
topological sort on the module to guarantee that all dependencies are respected
```

