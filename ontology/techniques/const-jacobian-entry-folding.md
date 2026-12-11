# (t, y, ẏ, 입력)과 무관함이 증명된 야코비안 원소는 컴파일 때 상수로 접어 매 평가에서 제외 (`const-jacobian-entry-folding`)

- 분류: `differentiation`
- 병목: `algorithmic-complexity`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [pybamm-team/PyBaMM](../../analyses/pybamm-team__PyBaMM.md)

- 근거: [packages/pybamm-rust/pybamm-core/src/const_entries.rs · const_entries](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/src/const_entries.rs)
- 학습에 쓰는 법: 선형 항이 많은 이산화 PDE 야코비안에서 상수 블록을 한 번만 계산
- 함정: 비유한 상수 인자가 접힐 수 있음(원래 스윕은 NaN) — 문서 명시

```
//! Jacobian entries a compile pass proves independent of (t, y, y_dot, inputs).
```

