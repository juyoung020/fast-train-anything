# POD 기저로 φᵀA 를 행 블록 배치로 직접 누적하고(전체 A 저장 없음) φᵀAφ 축소계를 푼 뒤 μ=φμ_r 로 복원 (`pod-projected-assembly`)

- 분류: `model-reduction`
- 병목: `algorithmic-complexity`, `memory-capacity`
- 사용 저장소: 1개

## 사례

### [LSDOlab/VortexAD](../../analyses/LSDOlab__VortexAD.md)

- 근거: [VortexAD/core/pm/source_doublet/mu_sigma_solver.py · compute_batched_aic_POD_new (phi_T_AIC_batch_func, compute_phi_T_aic_mat_mat) / mu_sigma_solver ROM 분기 (csdl.solve_linear(AIC_red, RHS_red))](https://github.com/LSDOlab/VortexAD/blob/f8df3414b06a54c5f3f1bdb7c43333636015d964/VortexAD/core/pm/source_doublet/mu_sigma_solver.py)
- 학습에 쓰는 법: 반복해서 푸는 큰 선형계는 오프라인 기저로 투영해 작은 계만 푼다. 투영은 원 행렬을 저장하지 않고 블록 단위로 한다.
- 함정: phi_T_AIC_batch_func 의 batch_size 가 2로 하드코딩돼 있다(인자 무시)
- 함정: 주석에 'OLD, DOESN'T WORK?' 같은 실험 흔적이 남아 있다

