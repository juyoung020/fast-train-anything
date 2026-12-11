# 좁은 행은 순방향 접선, 넓은 야코비안 행은 역방향(adjoint, SSA 테이프)으로 조립 (`forward-reverse-mode-selection`)

- 분류: `differentiation`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [pybamm-team/PyBaMM](../../analyses/pybamm-team__PyBaMM.md)

- 근거: [packages/pybamm-rust/pybamm-core/src/adjoint.rs · 역방향 VJP 행 조립](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/src/adjoint.rs), [packages/pybamm-rust/pybamm-core/src/tangent.rs · 순방향 접선](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/src/tangent.rs), [packages/pybamm-rust/pybamm-core/src/row_extract.rs · 넓은 출력 행을 독립 스칼라 식으로 추출](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/src/row_extract.rs)
- 학습에 쓰는 법: 미분 가능 시뮬에서 입력·출력 폭에 따라 JVP/VJP 를 고름
- 함정: 두 모드가 같은 값을 내도록 sqrt·hypot·분수 pow 분모의 0 처리 규칙을 맞춤

```
//! Reverse-mode (VJP) assembly of dense Jacobian rows.
//! Tapes use a no-reuse (SSA) layout so every operand slot is a stable value-tape offset
```

