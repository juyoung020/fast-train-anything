# avianphysics/avian 분석

## 개요
Bevy ECS Rust 강체 물리(2D/3D). 임펄스 솔버 + 하위 스텝 + 소프트 제약, XPBD 조인트(선택), 추측 충돌 + 선택적 스윕 CCD. commit 85e3875.

## 속도 주장
없음(README 의 스레드별 표는 출력 형식 예시, 장비 미기재).

## 기법
1. **그래프 색칠 락 없는 병렬** — `src/dynamics/solver/constraint_graph.rs`: 탐욕 간선 색칠 24색(마지막=overflow 직렬), 정적 물체 제약은 뒤 4색. `plugin.rs` `solve_contacts`: overflow 먼저 직렬 → 색별 `par_for_each(…, 64, …)`, `get_pair_unchecked_mut` 는 색칠이 중복 없음을 보장해서 unsafe 허용. → 락·원자 연산 0.
2. **직렬/병렬 임계** — `src/utils.rs`: 스레드 1개거나 개체 수 < 임계면 직렬(가벼운 작업 기준 측정값).
3. **압축 SolverBody** — 깨어 있는 동적·키네마틱만 연속 배열, 정적·수면은 더미.
4. **하위 스텝 파이프라인** — 속도 적분 → 웜스타트 → 바이어스 풀이 → 위치 적분 → 완화(바이어스 없음) → 반발 → 기록 → 임펄스 저장.
5. **섬 수면** — `islands/sleeping.rs`.
6. **const 제네릭 분기 제거** — `solve_contacts::<USE_BIAS>`.

## 학습에 쓰는 법
GPU 접촉 풀이를 atomicAdd 대신 색별 배치로(결정성도 확보), 작은 배치는 직렬 분기.

## 측정
`benches` CLI: 스레드 범위 × 스텝 × 반복, 평균/최소 ms/step, CSV.

## 출처
- https://github.com/avianphysics/avian/blob/85e38751db4028363d02c683a8905da41f4edbaf/src/dynamics/solver/constraint_graph.rs
- https://github.com/avianphysics/avian/blob/85e38751db4028363d02c683a8905da41f4edbaf/src/dynamics/solver/plugin.rs
- https://github.com/avianphysics/avian/blob/85e38751db4028363d02c683a8905da41f4edbaf/src/dynamics/solver/solver_body/mod.rs
- https://github.com/avianphysics/avian/blob/85e38751db4028363d02c683a8905da41f4edbaf/src/utils.rs
- https://github.com/avianphysics/avian/blob/85e38751db4028363d02c683a8905da41f4edbaf/benches/README.md
