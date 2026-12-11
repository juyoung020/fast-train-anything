# 전처리 분해는 Newton 스텝당 1회, 적용은 Krylov 반복마다 (`factor-apply-split`)

- 분류: `linear-algebra`
- 병목: `algorithmic-complexity`, `wallclock-eval-cost`
- 사용 저장소: 7개

다른 이름: GP 커널 행렬 Cholesky 를 fit 때 1회, 질의마다 cho_solve 만 / LU(dgetrf/sgetrf) 한 번, 여러 우변 back-substitution / Newton 반복 간 분해·전처리 재사용(factorize_every_newtonstep=false), 시간 스텝 i 번마다만 재분해 / 비선형 풀이 때 LU 분해 → 미분 선형 풀이에 전치 재사용 / 영향계수 행렬 LU 한 번 분해 후 여러 우변에 재사용 / 유입 행렬 LU·곱을 설정 시 한 번 계산, 스텝에서는 적용만 / 전처리 분해는 Newton 스텝당 1회, 적용은 Krylov 반복마다

## 사례

### [DLR-RM/CAPOF](../../analyses/DLR-RM__CAPOF.md)

- 근거: [capof/gp_scikit.py · GaussianProcessRegressorEpistemic.fit, epistemic_gradient](https://github.com/DLR-RM/CAPOF/blob/ed0df49f32c5d6494a8a5a886d652e7f86844be7/capof/gp_scikit.py)
- 학습에 쓰는 법: 제어 루프 안에서 매 스텝 GP 를 질의하는 정책은 분해를 학습 시 1회로 고정하고 적용만 반복한다.
- 함정: check_finite=False 로 검사 비용을 줄이지만 NaN 입력은 조용히 전파

```
K = self.kernel_(self.X_train_)
K[np.diag_indices_from(K)] += self.epi_reg
self.K_ = cholesky(K, lower=GPR_CHOLESKY_LOWER, check_finite=False)
...
beta = cho_solve((self.K_, GPR_CHOLESKY_LOWER), K_trans.T, check_finite=False)
```

### [ImperialCollegeLondon/sharpy](../../analyses/ImperialCollegeLondon__sharpy.md)

- 근거: [sharpy/linear/src/linuvlm.py · Dynamic.assemble_ss (scalg.lu_factor(A0) → lu_solve 여러 번)](https://github.com/ImperialCollegeLondon/sharpy/blob/3659903672484356ce56d73c727c74b7f629b900/sharpy/linear/src/linuvlm.py)
- 학습에 쓰는 법: 고정 형상 공력 영향계수처럼 시간에 안 변하는 행렬은 한 번 분해해 매 스텝 lu_solve 만 한다.

```
LU, P = scalg.lu_factor(A0)
AinvAW = scalg.lu_solve((LU, P), A0W)
```

### [PsuAeroacoustics/OpenCOPTER](../../analyses/PsuAeroacoustics__OpenCOPTER.md)

- 근거: [source/opencopter/inflow/huangpeters/system.d · L_c_inv / VLM_c / QS_c_mat 사전 계산](https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/source/opencopter/inflow/huangpeters/system.d)
- 학습에 쓰는 법: 스텝 루프에서 상수 행렬의 분해·역행렬을 다시 하지 않는다.

### [WIAS-PDELib/VoronoiFVM.jl](../../analyses/WIAS-PDELib__VoronoiFVM.jl.md)

- 근거: [src/vfvm_solvercontrol.jl · factorize_every_newtonstep / factorize_every_timestep](https://github.com/WIAS-PDELib/VoronoiFVM.jl/blob/0e89c506fe5e16a9313599b26735a85ffc9e140e/src/vfvm_solvercontrol.jl), [src/vfvm_linsolve.jl · _solve_linear! (reinit!(state.linear_cache; A, b, reuse_precs))](https://github.com/WIAS-PDELib/VoronoiFVM.jl/blob/0e89c506fe5e16a9313599b26735a85ffc9e140e/src/vfvm_linsolve.jl)
- 학습에 쓰는 법: 암시적 적분 환경에서 Jacobian 분해를 여러 스텝 재사용(Shamanskii/수정 Newton).
- 함정: 거부된 스텝은 강제로 새 분해(문서). 재사용하면 Newton 수렴이 느려질 수 있어 트레이드오프.

### [giovannicatalani/jax-rans](../../analyses/giovannicatalani__jax-rans.md)

- 근거: [src/jaxrans/solvers/preconditioners.py · line_implicit_j / chain_solver](https://github.com/giovannicatalani/jax-rans/blob/f3e67e8042f6993f1f1fccf4c7dc5b788c7f97c9/src/jaxrans/solvers/preconditioners.py)
- 학습에 쓰는 법: 같은 연산자로 여러 번 푸는 경우 분해를 캐시.

### [mdolab/OpenAeroStruct](../../analyses/mdolab__OpenAeroStruct.md)

- 근거: [openaerostruct/aerodynamics/solve_matrix.py · SolveMatrix.solve_nonlinear / linearize / solve_linear (lu_factor, lu_solve trans=0/1)](https://github.com/mdolab/OpenAeroStruct/blob/011f43c8b79af91c1bbb50e27b0a242b8f5f1b98/openaerostruct/aerodynamics/solve_matrix.py), [openaerostruct/structures/fem.py · FEM.solve_nonlinear (splu(K)) / solve_linear](https://github.com/mdolab/OpenAeroStruct/blob/011f43c8b79af91c1bbb50e27b0a242b8f5f1b98/openaerostruct/structures/fem.py)
- 학습에 쓰는 법: 암시적 층·미분 가능 시뮬에서 순방향 분해를 역전파 adjoint 풀이에 trans=1 로 재사용.
- 함정: linearize 에서 lu_factor 를 다시 호출 — 같은 행렬이면 중복 분해(반면교사)

```
def solve_nonlinear(self, inputs, outputs):
    self.lu = lu_factor(inputs["mtx"])
    outputs["circulations"] = lu_solve(self.lu, inputs["rhs"])
def solve_linear(self, d_outputs, d_residuals, mode):
    if mode == "fwd": d_outputs[...] = lu_solve(self.lu, d_residuals[...], trans=0)
    else:             d_residuals[...] = lu_solve(self.lu, d_outputs[...], trans=1)
```

### [techwinder/flow5](../../analyses/techwinder__flow5.md)

- 근거: [flow5-lib/analysis3d/panelanalysis.cpp · PanelAnalysis::LUfactorize / backSubUnitRHS](https://github.com/techwinder/flow5/blob/66031cf70c57454f56dd2be7add6d682f87eedd1/flow5-lib/analysis3d/panelanalysis.cpp)
- 학습에 쓰는 법: 같은 행렬로 여러 조건을 풀 때 분해는 한 번.

