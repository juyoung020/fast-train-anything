# bevyengine/bevy

## 개요
Rust ECS 게임 엔진. 학습과 직접 관련은 없지만 "많은 개체를 CPU 에서 빠르게 갱신하는" 데이터 지향 설계의 교과서. relevance: partial.

## 속도 주장
없음(벤치는 criterion 비교용).

## 기법
1. **아키타입 테이블(SoA)** — `crates/bevy_ecs/src/storage/mod.rs`: Tables=열 연속, SparseSets=잦은 삽입/삭제.
2. **연속 슬라이스 반복 + AVX2** (contiguous-slice-iteration, 신규) — `benches/.../iter_simple_contiguous_avx2.rs`.
3. **접근 충돌 비트셋 병렬 스케줄** (access-conflict-parallel-scheduler, 신규) — `schedule/executor/multi_threaded.rs`.
4. **par_iter 배치 전략** (batching-strategy-par-iter, 신규) — `batching.rs`.
5. **고정 타임스텝** (fixed-timestep-accumulator) — `bevy_time/src/fixed.rs`.

## 학습에 쓰는 법
- CPU 다중 에이전트 시뮬은 필드별 배열 + 테이블 단위 슬라이스 커널 + 단계별 읽기/쓰기 선언으로 자동 병렬.

## 출처
- https://github.com/bevyengine/bevy/blob/3818d2003a0f3f1ac4b7ed188a60995cbccfcfcc/crates/bevy_ecs/src/storage/mod.rs
- https://github.com/bevyengine/bevy/blob/3818d2003a0f3f1ac4b7ed188a60995cbccfcfcc/benches/benches/bevy_ecs/iteration/iter_simple_contiguous_avx2.rs
- https://github.com/bevyengine/bevy/blob/3818d2003a0f3f1ac4b7ed188a60995cbccfcfcc/crates/bevy_ecs/src/schedule/executor/multi_threaded.rs
- https://github.com/bevyengine/bevy/blob/3818d2003a0f3f1ac4b7ed188a60995cbccfcfcc/crates/bevy_ecs/src/batching.rs
