# 상태천이행렬 Φ·B_d·C_d 의 구조적 비영 원소만 변분 방정식에 넣어 적분 (`sparse-variational-ode-compaction`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [OpenSCvx/OpenSCvx](../../analyses/OpenSCvx__OpenSCvx.md)

- 근거: [openscvx/discretization/linearize_discretize_sparse.py · LinearizeDiscretizeSparse.get_solver](https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/openscvx/discretization/linearize_discretize_sparse.py), [openscvx/discretization/linearize_discretize.py · _dVdt / _calculate_discretization](https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/openscvx/discretization/linearize_discretize.py)
- 학습에 쓰는 법: 다중 슈팅 선형화(구간별 A,B 이산화)에서 증강 ODE 차원을 nnz 로 줄여 적분 비용 감소
- 함정: 패턴이 없거나 완전 밀집이면 밀집 경로로 대체

```
# reduces the ODE system dimension from n_x + n_x² + 2·n_x·n_u
# to n_x + nnz_Ad + nnz_Bd + nnz_Cd per segment.
```

