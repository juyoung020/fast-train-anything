# 입력 파라미터 집합 여러 개를 rayon 풀로 병렬 풀이, 직렬 루프와 비트 동일 (`parallel-input-sets-bit-identical`)

- 분류: `cpu-parallel`
- 병목: `wallclock-eval-cost`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [pybamm-team/PyBaMM](../../analyses/pybamm-team__PyBaMM.md)

- 근거: [packages/pybamm-rust/pybamm-core/src/solver/batch.rs · PreparedSolver::solve 팬아웃](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/src/solver/batch.rs), [packages/pybamm/src/pybamm/solvers/idaklu_solver.py · options num_threads / num_solvers](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm/src/pybamm/solvers/idaklu_solver.py)
- 학습에 쓰는 법: 파라미터 무작위화 환경 배치를 코어 병렬로 풀되 직렬과 동일 결과를 테스트로 고정
- 함정: faer 전역 병렬 설정은 프로세스 전체 — 호스트가 끄면 그 설정을 읽는 호출이 panic(전용 테스트)

```
//! A fan-out over PreparedSolver::solve, so a batch is bit-identical to the serial loop.
//! Runs on the ambient rayon pool; wrap the call in ThreadPool::install to set its width.
```

