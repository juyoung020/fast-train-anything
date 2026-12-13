# Regularization μ ×10 up / ÷5 down by step length (`levenberg-regularization-schedule`)

- Category: `convergence-control`
- Bottleneck: `ill-conditioning`, `iteration-count`
- Repositories: 1

Also known as: Regularization mu increased x10 / decreased /5 depending on step length

## Cases

### [loco-3d/crocoddyl](../../analyses/loco-3d__crocoddyl.md)

- Evidence: [include/crocoddyl/core/solvers/fddp.hxx · reg_incfactor_(10), reg_decfactor_(5), increaseRegularization / decreaseRegularization](https://github.com/loco-3d/crocoddyl/blob/4d12efc344344d2bcfc8a9ffdd67df4b1afea70d/include/crocoddyl/core/solvers/fddp.hxx)
- Use in training: Reference for damping-factor schedules in second-order policy optimization and system identification.
- Pitfalls: Adds the same preg_ to the diagonals of Vxx and Qxx/Quu.

