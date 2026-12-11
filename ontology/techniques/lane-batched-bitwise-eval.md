# K 레인 배치 평가·배치 접선 스윕 - 레인별 누적 순서를 스칼라와 같게 해 비트 동일 보장, 레인 폭은 테이프 모양으로 비용 모델 선택 (`lane-batched-bitwise-eval`)

- 분류: `vectorization`
- 병목: `memory-bandwidth`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [pybamm-team/PyBaMM](../../analyses/pybamm-team__PyBaMM.md)

- 근거: [packages/pybamm-rust/pybamm-core/src/eval_batch.rs · CompiledExpr::eval_batch](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/src/eval_batch.rs), [packages/pybamm-rust/pybamm-core/src/tangent_batch.rs · run_tangent_batch / walk_costs](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/src/tangent_batch.rs)
- 학습에 쓰는 법: 여러 시점·여러 시드 방향을 한 테이프 순회로 처리하되 결과는 단일 평가와 비트 동일하게 유지
- 함정: 비용 모델 상수는 Apple M4 에서 맞춘 값(주석) — 다른 CPU에선 최적 폭이 다를 수 있음

```
//! Lane-batched (K-wide) primal evaluator: slot i maps to lanes [i*k, (i+1)*k),
//! with results bitwise identical to k independent eval calls.
/// Per-lane arithmetic is width-independent, so a plan moves no bits, only time.
```

