# 물리 엔진이 보고한 변경 링크만 ECM 에 반영(없으면 전수 비교) (`changed-only-sync`)

- 분류: `data-pipeline`
- 병목: `algorithmic-complexity`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [gazebosim/gz-sim](../../analyses/gazebosim__gz-sim.md)

- 근거: [src/systems/physics/Physics.cc · PhysicsPrivate::ChangedLinks (ChangedWorldPoses)](https://github.com/gazebosim/gz-sim/blob/b24cfeade5084df4712d5e232678784c17a39706/src/systems/physics/Physics.cc), [src/systems/physics/Physics.cc · linkWorldPoses — skipping pose updates if a link's pose didn't change](https://github.com/gazebosim/gz-sim/blob/b24cfeade5084df4712d5e232678784c17a39706/src/systems/physics/Physics.cc)
- 학습에 쓰는 법: 시뮬→관측 버퍼 동기화를 변경된 개체만(dirty set) 하도록 — 정지 물체 많은 장면에서 이득
- 함정: 엔진이 ChangedWorldPoses 를 지원하지 않으면 모든 링크 순회 폴백

