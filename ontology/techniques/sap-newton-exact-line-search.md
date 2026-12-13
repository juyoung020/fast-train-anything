# Solve SAP contact with convex Newton + exact/backtracking line search, skipping factorization if the initial guess has converged (`sap-newton-exact-line-search`)

- Category: `contact-collision`
- Bottleneck: `compute-bound`, `iteration-count`
- Repositories: 1

Also known as: SAP contact problem with convex Newton + exact/backtracking line search, skipping factorization if the initial guess is already converged

## Cases

### [RobotLocomotion/drake](../../analyses/RobotLocomotion__drake.md)

- Evidence: [multibody/contact_solvers/sap/sap_solver.cc · SapSolver::SolveWithGuess (momentum_residual <= abs_tol + rel_tol*momentum_scale, LineSearchType kBackTracking/kExact)](https://github.com/RobotLocomotion/drake/blob/b7e435642eec13fdfa17b15b1c892ede74df4c6b/multibody/contact_solvers/sap/sap_solver.cc), [multibody/contact_solvers/sap/sap_solver.cc · DoNewtonWithBisectionFallback](https://github.com/RobotLocomotion/drake/blob/b7e435642eec13fdfa17b15b1c892ede74df4c6b/multibody/contact_solvers/sap/sap_solver.cc)
- Use in training: Turning rigid contact into convex optimization and using an unconditionally convergent Newton stabilizes step time in contact-heavy scenes. Using the previous step's solution as the initial value usually takes 1-2 iterations.
- Pitfalls: Exact line search falls back to bisection when 1D Newton fails - the iteration cap needs management
- Pitfalls: Both a cost criterion and a momentum-residual criterion must be used for early termination to be safe

