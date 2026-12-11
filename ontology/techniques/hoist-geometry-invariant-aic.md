# 형상이 고정이면 영향계수 행렬(AIC)을 조건 축에서 한 번만 계산하고, 우변만 조건마다 matvec (`hoist-geometry-invariant-aic`)

- 분류: `problem-structure`
- 병목: `algorithmic-complexity`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [LSDOlab/VortexAD](../../analyses/LSDOlab__VortexAD.md)

- 근거: [VortexAD/core/pm/source_doublet/mu_sigma_solver.py · mu_sigma_solver (constant_geometry → AIC_sigma[0,:,:] 를 루프에서 재사용) / compute_batched_aic_POD_new (num_nodes_geom = 1)](https://github.com/LSDOlab/VortexAD/blob/f8df3414b06a54c5f3f1bdb7c43333636015d964/VortexAD/core/pm/source_doublet/mu_sigma_solver.py)
- 학습에 쓰는 법: 배치 시뮬에서 환경 간 공유되는 불변 행렬(형상·관성)은 배치 축 없이 한 번만 계산한다.
- 함정: constant_geometry 가 아니면 AIC 가 (num_nodes, N, N) 이라 메모리가 조건 수에 비례한다

