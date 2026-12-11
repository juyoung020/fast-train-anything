# 일반화 Riccati 역방향 재귀로 OCP KKT 계 풀이(등식 제약은 단계별 LU 랭크 분해로 다음 단계에 전달) (`riccati-structure`)

- 분류: `linear-algebra`
- 병목: `algorithmic-complexity`, `ill-conditioning`
- 사용 저장소: 5개

다른 이름: DDP 후방 패스 — 노드별 작은 Q 블록 구성 후 Quu Cholesky로 K, k / HPIPM 내부점 QP(Riccati 재귀, BLASFEO 소형 행렬 커널), 모드 BALANCE 기본·SPEED/SPEED_ABS/ROBUST / iLQG 역방향 패스(Riccati) + boxQP 제어 제약 + 정규화 유형 선택 / 근위(proximal) Riccati 재귀로 LQ 부분문제 풀이 / 일반화 Riccati 역방향 재귀로 OCP KKT 계 풀이(등식 제약은 단계별 LU 랭크 분해로 다음 단계에 전달)

## 사례

### [Simple-Robotics/aligator](../../analyses/Simple-Robotics__aligator.md)

- 근거: [include/aligator/gar/proximal-riccati.hxx · ProximalRiccatiSolver::backward / forward](https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/include/aligator/gar/proximal-riccati.hxx), [include/aligator/gar/riccati-kernel.hxx · ProximalRiccatiKernel::backwardImpl](https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/include/aligator/gar/riccati-kernel.hxx)
- 학습에 쓰는 법: 모델 기반 RL·MPC 정책 개선 단계의 LQ 부분문제를 밀집 KKT 대신 시간 재귀로 풀어 지평선 N에 선형 비용으로 만든다
- 함정: 근위 항 mueq가 0에 가까우면 등식 제약 블록이 특이해진다

### [acados/acados](../../analyses/acados__acados.md)

- 근거: [acados/ocp_qp/ocp_qp_hpipm.c · d_ocp_qp_ipm_arg_set_default(BALANCE, ...), hpipm_mode](https://github.com/acados/acados/blob/49c5186b6957ffa00096165b1d4e2763877d6324/acados/ocp_qp/ocp_qp_hpipm.c)
- 학습에 쓰는 법: 시간 구조 QP 는 희소 범용 솔버 대신 단계별 Riccati 로 O(N n^3) 에 푼다.
- 함정: SPEED 모드는 강건성 감소

### [google-deepmind/mujoco_mpc](../../analyses/google-deepmind__mujoco_mpc.md)

- 근거: [mjpc/planners/ilqg/backward_pass.cc · (backward pass)](https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/mjpc/planners/ilqg/backward_pass.cc), [mjpc/planners/ilqg/boxqp.h · (boxQP)](https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/mjpc/planners/ilqg/boxqp.h)
- 학습에 쓰는 법: 모델 기반 교사(iLQR)로 RL 시연을 만들 때 Riccati 구조로 지평선 선형 비용.

### [loco-3d/crocoddyl](../../analyses/loco-3d__crocoddyl.md)

- 근거: [include/crocoddyl/core/solvers/fddp.hxx · computeActionValueFunction / computePolicy (Quu_llt_)](https://github.com/loco-3d/crocoddyl/blob/4d12efc344344d2bcfc8a9ffdd67df4b1afea70d/include/crocoddyl/core/solvers/fddp.hxx)
- 학습에 쓰는 법: 시간 지평선 문제의 선형계는 전체 KKT 대신 O(T) Riccati 재귀로.
- 함정: Fx^T Vxx 를 FxTVxx_p_ 로 한 번 계산해 Qxx·Qxu 둘 다에 재사용(중복 곱 제거).
- 함정: Cholesky 실패는 backward_error 예외 → 정규화 증가로 재시도.

```
FxTVxx_p_[t].noalias() = data->Fx.transpose() * Vxx_p;
Qxx_[t].noalias() += FxTVxx_p_[t] * data->Fx;
Quu_llt_[t].compute(Quu_[t]);
K_[t] = Qxu_[t].transpose(); Quu_llt_[t].solveInPlace(K_[t]);
```

### [meco-group/fatrop](../../analyses/meco-group__fatrop.md)

- 근거: [src/ocp/aug_system_solver.cpp · AugSystemSolver<OcpType>::solve (SUBSDYN / TRANSFORM_AND_SUBSEQ / SCHUR 단계)](https://github.com/meco-group/fatrop/blob/cdc9ee048d08fb7a3a9eb993b0dad1e595df7373/src/ocp/aug_system_solver.cpp)
- 학습에 쓰는 법: MPC 정책·전문가 시연 생성에서 지평선 길이 K 에 선형(O(K·n³))인 KKT 풀이 — 밀집 풀이 대비 큰 K 에서 결정적
- 함정: 남은 등식 수가 nx 를 넘으면 NOFULL_RANK, Cholesky 피벗 검사 실패 시 INDEFINITE 반환(관성 보정 필요)
- 함정: 주석상 SYRK 일부 기능 미구현으로 불필요한 gecp 복사가 남아 있음

```
gemm_nt(nu + nx + 1, nxp1, nxp1, 1.0, jacobian.BAbt[k], 0, 0, Ppt[k + 1], ...);
syrk_ln_mn(nu + nx + 1, nu + nx, nxp1, 1.0, AL[0], 0, 0, jacobian.BAbt[k], ...);
lu_fact_transposed(gamma_k, nu + nx + 1, nu, rank_k, Ggt_stripe[0], Pl[k], Pr[k], lu_fact_tol);
potrf_l_mn(nu - rank_k + nx + 1, nu - rank_k, RSQrq_hat_curr_p[0], 0, 0, Llt[k], 0, 0);
```

