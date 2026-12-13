# Riccati recursion + small-matrix kernels (`riccati-structure`)

- Category: `linear-algebra`
- Bottleneck: `algorithmic-complexity`, `ill-conditioning`
- Repositories: 5

Also known as: DDP backward pass — build small per-node Q blocks, then K, k via Cholesky of Quu / HPIPM interior-point QP (Riccati recursion, BLASFEO small-matrix kernels), mode BALANCE by default, SPEED/SPEED_ABS/ROBUST / Solve LQ subproblems with proximal Riccati recursion / Solve the OCP KKT system with generalized Riccati backward recursion (equality constraints passed to the next stage via per-stage LU rank decomposition) / iLQG backward pass (Riccati) + boxQP control constraints + selectable regularization type

## Cases

### [Simple-Robotics/aligator](../../analyses/Simple-Robotics__aligator.md)

- Evidence: [include/aligator/gar/proximal-riccati.hxx · ProximalRiccatiSolver::backward / forward](https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/include/aligator/gar/proximal-riccati.hxx), [include/aligator/gar/riccati-kernel.hxx · ProximalRiccatiKernel::backwardImpl](https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/include/aligator/gar/riccati-kernel.hxx)
- Use in training: Solve the LQ subproblem of model-based RL/MPC policy-improvement steps by time recursion instead of dense KKT, making cost linear in horizon N
- Pitfalls: The equality-constraint block becomes singular when the proximal term mueq is near 0

### [acados/acados](../../analyses/acados__acados.md)

- Evidence: [acados/ocp_qp/ocp_qp_hpipm.c · d_ocp_qp_ipm_arg_set_default(BALANCE, ...), hpipm_mode](https://github.com/acados/acados/blob/49c5186b6957ffa00096165b1d4e2763877d6324/acados/ocp_qp/ocp_qp_hpipm.c)
- Use in training: Solve time-structured QPs with stage-wise Riccati in O(N n^3) instead of a generic sparse solver.
- Pitfalls: SPEED mode reduces robustness

### [google-deepmind/mujoco_mpc](../../analyses/google-deepmind__mujoco_mpc.md)

- Evidence: [mjpc/planners/ilqg/backward_pass.cc · (backward pass)](https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/mjpc/planners/ilqg/backward_pass.cc), [mjpc/planners/ilqg/boxqp.h · (boxQP)](https://github.com/google-deepmind/mujoco_mpc/blob/ff572a21e7c2bf9fda62e1862a758da7e9a8719b/mjpc/planners/ilqg/boxqp.h)
- Use in training: When generating RL demos with a model-based teacher (iLQR), Riccati structure gives horizon-linear cost.

### [loco-3d/crocoddyl](../../analyses/loco-3d__crocoddyl.md)

- Evidence: [include/crocoddyl/core/solvers/fddp.hxx · computeActionValueFunction / computePolicy (Quu_llt_)](https://github.com/loco-3d/crocoddyl/blob/4d12efc344344d2bcfc8a9ffdd67df4b1afea70d/include/crocoddyl/core/solvers/fddp.hxx)
- Use in training: For time-horizon problems, solve the linear system with O(T) Riccati recursion instead of the full KKT.
- Pitfalls: Compute Fx^T Vxx once as FxTVxx_p_ and reuse it for both Qxx and Qxu (removes duplicate products).
- Pitfalls: Cholesky failure raises backward_error -> retry with increased regularization.

```
FxTVxx_p_[t].noalias() = data->Fx.transpose() * Vxx_p;
Qxx_[t].noalias() += FxTVxx_p_[t] * data->Fx;
Quu_llt_[t].compute(Quu_[t]);
K_[t] = Qxu_[t].transpose(); Quu_llt_[t].solveInPlace(K_[t]);
```

### [meco-group/fatrop](../../analyses/meco-group__fatrop.md)

- Evidence: [src/ocp/aug_system_solver.cpp · AugSystemSolver<OcpType>::solve (SUBSDYN / TRANSFORM_AND_SUBSEQ / SCHUR stages)](https://github.com/meco-group/fatrop/blob/cdc9ee048d08fb7a3a9eb993b0dad1e595df7373/src/ocp/aug_system_solver.cpp)
- Use in training: In MPC policies and expert-demo generation, a KKT solve linear in horizon length K (O(K·n³)) - decisive for large K versus a dense solve
- Pitfalls: NOFULL_RANK if the remaining equality count exceeds nx, INDEFINITE returned on Cholesky pivot-check failure (inertia correction needed)
- Pitfalls: Per the comments some SYRK features are unimplemented, leaving unnecessary gecp copies

```
gemm_nt(nu + nx + 1, nxp1, nxp1, 1.0, jacobian.BAbt[k], 0, 0, Ppt[k + 1], ...);
syrk_ln_mn(nu + nx + 1, nu + nx, nxp1, 1.0, AL[0], 0, 0, jacobian.BAbt[k], ...);
lu_fact_transposed(gamma_k, nu + nx + 1, nu, rank_k, Ggt_stripe[0], Pl[k], Pr[k], lu_fact_tol);
potrf_l_mn(nu - rank_k + nx + 1, nu - rank_k, RSQrq_hat_curr_p[0], 0, 0, Llt[k], 0, 0);
```

