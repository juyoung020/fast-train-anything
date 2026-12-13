# Solve AutoDiff inputs in double, gradients via implicit function theorem reusing the Hessian factorization (`implicit-diff-reuse-factorization`)

- Category: `differentiation`
- Bottleneck: `algorithmic-complexity`, `compute-bound`
- Repositories: 1

Also known as: Solve AutoDiff inputs in double and get gradients by the implicit function theorem - reuse the Hessian factorization

## Cases

### [RobotLocomotion/drake](../../analyses/RobotLocomotion__drake.md)

- Evidence: [multibody/contact_solvers/sap/sap_solver.cc · SapSolver<AutoDiffXd>::SolveWithGuess (H·∂v/∂θ = −∂m/∂θ, EvalHessianFactorizationCache ... SolveInPlace)](https://github.com/RobotLocomotion/drake/blob/b7e435642eec13fdfa17b15b1c892ede74df4c6b/multibody/contact_solvers/sap/sap_solver.cc)
- Use in training: In differentiable sim, do not unroll the iterative solver with AD; get gradients by solving one more linear system with the matrix already factorized at the converged solution (cost independent of iteration count).
- Pitfalls: Gradients rest on the assumption that the solution converged - if not converged the gradient is wrong too

