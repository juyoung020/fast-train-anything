# KKT 행렬이 설계변수와 무관하면 설정 시 한 번 역행렬, 이후 matvec 한 번으로 내부 문제 풀이(뉴턴 0회) (`constant-kkt-prefactor`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [LSDOlab/lsdo_geo](../../analyses/LSDOlab__lsdo_geo.md)

- 근거: [lsdo_geo/core/parameterization/parameterization_solver.py · ParameterizationSolver.setup_constant_kkt](https://github.com/LSDOlab/lsdo_geo/blob/a52d21599ddf41c970a4df10caaa28ed4f27bd85/lsdo_geo/core/parameterization/parameterization_solver.py), [lsdo_geo/core/parameterization/parameterization_solver.py · ParameterizationSolver.solve_constant_kkt](https://github.com/LSDOlab/lsdo_geo/blob/a52d21599ddf41c970a4df10caaa28ed4f27bd85/lsdo_geo/core/parameterization/parameterization_solver.py)
- 학습에 쓰는 법: 학습 루프 안 반복 선형/QP 풀이의 행렬이 고정이면 루프 밖에서 한 번 분해하고 스텝마다 역대입만.
- 함정: 명시적 역행렬(inv/pinv) 사용 — 크기·조건수가 크면 LU 분해 재사용보다 부정확·비쌈(추정)
- 함정: W와 A가 정말 상수인지 사용자가 보장해야 함(플래그)

```
When True, the KKT matrix is inverted/factored once at setup, and every evaluation is
performed via a single direct back-substitution step (csdl.matvec) with zero Newton iterations.
self.kkt_matrix_inverse = np.linalg.inv(kkt_matrix)   # 실패 시 np.linalg.pinv
```

