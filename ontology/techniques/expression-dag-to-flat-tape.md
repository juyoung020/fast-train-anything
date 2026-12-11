# 식 DAG(아레나, u32 id, 자식<부모 불변식)를 고정 크기 명령 테이프 + 단일 스크래치 버퍼 + 상수 풀로 낮춰 인터프리트 (`expression-dag-to-flat-tape`)

- 분류: `codegen`
- 병목: `memory-bandwidth`, `python-overhead`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [pybamm-team/PyBaMM](../../analyses/pybamm-team__PyBaMM.md)

- 근거: [packages/pybamm-rust/pybamm-core/src/lib.rs · crate doc (Build/Rewrite/Differentiate/Lower/Evaluate/Assemble)](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/src/lib.rs), [packages/pybamm-rust/pybamm-core/src/ir/mod.rs · TypedIr / Slot / ConstPool](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/src/ir/mod.rs), [packages/pybamm-rust/pybamm-core/src/arena.rs · Arena / NodeId](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/src/arena.rs)
- 학습에 쓰는 법: 보상·관측·동역학을 기호식으로 쓰는 환경은 파이썬 트리 순회 대신 평면 테이프(또는 CUDA 커널)로 낮춰 평가
- 함정: 단순화가 결과 비트를 바꾸면 안 됨 → test_residual_bit_exactness 로 실제 모델에서 검사
- 함정: zero_propagate 는 0*inf 등에서 원래 NaN 인 곳을 0 으로 만듦(모듈 문서가 명시)

```
//! 1. Build: the bindings allocate nodes into an arena, sharing subexpressions by id.
//! 2. Rewrite: simplify(), zero_propagate(), cse() and dce().
//! 4. Lower: ir flattens the DAG into fixed-size instructions over one scratch buffer.
```

