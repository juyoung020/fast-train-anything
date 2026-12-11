# 깨어 있는 동적·키네마틱 물체만 연속 SolverBody 배열로(정적·수면은 더미) (`compact-solver-body-array`)

- 분류: `memory-layout`
- 병목: `cache-miss`, `memory-bandwidth`
- 사용 저장소: 1개

## 사례

### [avianphysics/avian](../../analyses/avianphysics__avian.md)

- 근거: [src/dynamics/solver/solver_body/mod.rs · SolverBody / SolverBodies — stored contiguously for awake, active bodies](https://github.com/avianphysics/avian/blob/85e38751db4028363d02c683a8905da41f4edbaf/src/dynamics/solver/solver_body/mod.rs)
- 학습에 쓰는 법: 핫루프용 압축 상태 배열을 별도로 두고 스텝 시작·끝에만 동기화
- 함정: 솔버 전후로 ECM↔SolverBody 복사(Prepare/Finalize) 비용

