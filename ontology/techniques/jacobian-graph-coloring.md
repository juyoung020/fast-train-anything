# 희소 패턴만으로 열 색칠, 색 수만큼 JVP 로 야코비안 압축(패턴 고정이라 모든 평가에 재사용) (`jacobian-graph-coloring`)

- 분류: `differentiation`
- 병목: `algorithmic-complexity`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: 알려진 희소 패턴에 열 그래프 색칠, 색 수만큼 JVP 로 희소 야코비안 복원 / 희소 패턴만으로 열 색칠, 색 수만큼 JVP 로 야코비안 압축(패턴 고정이라 모든 평가에 재사용)

## 사례

### [OpenSCvx/OpenSCvx](../../analyses/OpenSCvx__OpenSCvx.md)

- 근거: [openscvx/discretization/sparse_utils/sparse_jacobian.py · color_columns / _build_coloring_data / make_sparse_jacobian_fns](https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/openscvx/discretization/sparse_utils/sparse_jacobian.py)
- 학습에 쓰는 법: 차원 큰 동역학의 야코비안(선형화 MPC, 미분 가능 시뮬)을 n 번 대신 색 수만큼의 JVP 로
- 함정: 탐욕(first-fit) 색칠이라 최소 색 수 보장 아님. 색칠은 정적(컴파일 전) 계산

```
# Instead of computing all n_x (or n_u) columns via jax.jacfwd, we use column graph
# coloring to determine the minimum number of directional derivatives (JVPs) needed
col_order = np.argsort(-pattern.sum(axis=0))
```

### [pybamm-team/PyBaMM](../../analyses/pybamm-team__PyBaMM.md)

- 근거: [packages/pybamm-rust/pybamm-core/src/coloring.rs · 열 색칠](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/src/coloring.rs), [packages/pybamm-rust/pybamm-core/tests/test_coloring_correctness.rs · 색칠 정확성 테스트](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/tests/test_coloring_correctness.rs)
- 학습에 쓰는 법: 암시적 적분(강성 시뮬)의 야코비안 비용을 n 에서 색 수로

```
//! Column coloring that compresses a sparse Jacobian into few JVP passes.
//! Only the pattern is consulted, so a coloring stays valid for every evaluation.
```

