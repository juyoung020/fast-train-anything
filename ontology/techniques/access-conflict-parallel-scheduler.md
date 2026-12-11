# 시스템별 컴포넌트 접근 집합 충돌 비트셋으로 비충돌 시스템 자동 병렬 실행 (`access-conflict-parallel-scheduler`)

- 분류: `cpu-parallel`
- 병목: `developer-time`, `load-imbalance`
- 사용 저장소: 1개

## 사례

### [bevyengine/bevy](../../analyses/bevyengine__bevy.md)

- 근거: [crates/bevy_ecs/src/schedule/executor/multi_threaded.rs · MultiThreadedExecutor (conflicting_systems: FixedBitSet)](https://github.com/bevyengine/bevy/blob/3818d2003a0f3f1ac4b7ed188a60995cbccfcfcc/crates/bevy_ecs/src/schedule/executor/multi_threaded.rs)
- 학습에 쓰는 법: 시뮬 단계(물리·센서·보상)를 읽기/쓰기 집합으로 선언하면 독립 단계가 자동으로 병렬화된다.
- 함정: 배타 시스템·지연 명령(apply_deferred)이 동기화 지점이 됨

```
/// The set of systems whose `component_access_set()` conflicts with this one.
conflicting_systems: FixedBitSet,
/// Runs the schedule using a thread pool. Non-conflicting systems can run in parallel.
```

