# Separate preconditioner factorization from application (`factor-apply-split`)

- Category: `linear-algebra`
- Bottleneck: `algorithmic-complexity`, `compute-bound`, `wallclock-eval-cost`
- Repositories: 10

Also known as: Cholesky of the GP kernel matrix once at fit, only cho_solve per query / Compute the inflow-matrix LU and products once at setup and only apply them in steps / Factor the aerodynamic influence coefficient matrix (AIC) once with scipy.linalg.lu_factor and reuse lu_solve for the primal RHS and 5 derivative RHSs / Factor the influence coefficient matrix with LU once and reuse for many right-hand sides / Factorize the equilibrium-residual Jacobian J once with scaled partial pivoting and solve the implicit total derivatives J*du/dx=-Rx for all input directions (state, reactant mass ratios) in bulk / LU-factorize at the nonlinear solve and reuse the transpose for the derivative linear solve / One LU (dgetrf/sgetrf), back-substitution for several right-hand sides / Preconditioner factorization once per Newton step, applied at every Krylov iteration / Reuse factorization and preconditioner across Newton iterations (factorize_every_newtonstep=false), refactor only every i time steps / Share the Hessian factorization cache (block-sparse supernodal) between forward and gradient

## Cases

### [DLR-RM/CAPOF](../../analyses/DLR-RM__CAPOF.md)

- Evidence: [capof/gp_scikit.py · GaussianProcessRegressorEpistemic.fit, epistemic_gradient](https://github.com/DLR-RM/CAPOF/blob/ed0df49f32c5d6494a8a5a886d652e7f86844be7/capof/gp_scikit.py)
- Use in training: For policies querying a GP every step inside a control loop, fix the decomposition once at training and repeat only the application.
- Pitfalls: check_finite=False cuts check cost but silently propagates NaN inputs

```
K = self.kernel_(self.X_train_)
K[np.diag_indices_from(K)] += self.epi_reg
self.K_ = cholesky(K, lower=GPR_CHOLESKY_LOWER, check_finite=False)
...
beta = cho_solve((self.K_, GPR_CHOLESKY_LOWER), K_trans.T, check_finite=False)
```

### [ImperialCollegeLondon/sharpy](../../analyses/ImperialCollegeLondon__sharpy.md)

- Evidence: [sharpy/linear/src/linuvlm.py · Dynamic.assemble_ss (scalg.lu_factor(A0) → lu_solve many times)](https://github.com/ImperialCollegeLondon/sharpy/blob/3659903672484356ce56d73c727c74b7f629b900/sharpy/linear/src/linuvlm.py)
- Use in training: For time-invariant matrices like fixed-geometry aero influence coefficients, factor once and only lu_solve each step.

```
LU, P = scalg.lu_factor(A0)
AinvAW = scalg.lu_solve((LU, P), A0W)
```

### [PsuAeroacoustics/OpenCOPTER](../../analyses/PsuAeroacoustics__OpenCOPTER.md)

- Evidence: [source/opencopter/inflow/huangpeters/system.d · L_c_inv / VLM_c / QS_c_mat precomputed](https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/source/opencopter/inflow/huangpeters/system.d)
- Use in training: Do not re-factor or re-invert constant matrices in the step loop.

### [RobotLocomotion/drake](../../analyses/RobotLocomotion__drake.md)

- Evidence: [multibody/contact_solvers/sap/sap_solver.cc · EvalHessianFactorizationCache / block_sparse_supernodal_solver](https://github.com/RobotLocomotion/drake/blob/b7e435642eec13fdfa17b15b1c892ede74df4c6b/multibody/contact_solvers/sap/sap_solver.cc), [multibody/contact_solvers/sap/contact_problem_graph.h · ContactProblemGraph / ConstraintCluster (groups constraints of the same clique pair into a block-sparse structure)](https://github.com/RobotLocomotion/drake/blob/b7e435642eec13fdfa17b15b1c892ede74df4c6b/multibody/contact_solvers/sap/contact_problem_graph.h)
- Use in training: Group contact constraints into blocks per rigid-body (clique) pair to reduce sparse-factorization cost.

### [WIAS-PDELib/VoronoiFVM.jl](../../analyses/WIAS-PDELib__VoronoiFVM.jl.md)

- Evidence: [src/vfvm_solvercontrol.jl · factorize_every_newtonstep / factorize_every_timestep](https://github.com/WIAS-PDELib/VoronoiFVM.jl/blob/0e89c506fe5e16a9313599b26735a85ffc9e140e/src/vfvm_solvercontrol.jl), [src/vfvm_linsolve.jl · _solve_linear! (reinit!(state.linear_cache; A, b, reuse_precs))](https://github.com/WIAS-PDELib/VoronoiFVM.jl/blob/0e89c506fe5e16a9313599b26735a85ffc9e140e/src/vfvm_linsolve.jl)
- Use in training: Reuse the Jacobian factorization over several steps in implicit-integration environments (Shamanskii/modified Newton).
- Pitfalls: Rejected steps force a new factorization (docs). Reuse can slow Newton convergence, a trade-off.

### [byuflowlab/flightlab](../../analyses/byuflowlab__flightlab.md)

- Evidence: [flightlab/vlm/analyses.py · steady_analysis](https://github.com/byuflowlab/flightlab/blob/5423d4f472c831121f45c6750f760359cd3d8cb8/flightlab/vlm/analyses.py)
- Use in training: When the system matrix is fixed and many RHSs are solved (stability derivatives, control surfaces, multiple loads), do the O(N^3) factorization once and repeat only O(N^2) triangular solves.
- Pitfalls: Currently 5 RHSs are solved in a loop of separate lu_solve calls; packing them into a 2D matrix for one BLAS-3 lu_solve could add speedup on large panel counts (estimate)

```
lu = sla.lu_factor(system.AIC)
system.gamma = sla.lu_solve(lu, system.w)
if derivatives:
    system.dgamma = {name: sla.lu_solve(lu, dw[name]) for name in DERIVS}
```

### [giovannicatalani/jax-rans](../../analyses/giovannicatalani__jax-rans.md)

- Evidence: [src/jaxrans/solvers/preconditioners.py · line_implicit_j / chain_solver](https://github.com/giovannicatalani/jax-rans/blob/f3e67e8042f6993f1f1fccf4c7dc5b788c7f97c9/src/jaxrans/solvers/preconditioners.py)
- Use in training: Cache the factorization when solving repeatedly with the same operator.

### [mdolab/OpenAeroStruct](../../analyses/mdolab__OpenAeroStruct.md)

- Evidence: [openaerostruct/aerodynamics/solve_matrix.py · SolveMatrix.solve_nonlinear / linearize / solve_linear (lu_factor, lu_solve trans=0/1)](https://github.com/mdolab/OpenAeroStruct/blob/011f43c8b79af91c1bbb50e27b0a242b8f5f1b98/openaerostruct/aerodynamics/solve_matrix.py), [openaerostruct/structures/fem.py · FEM.solve_nonlinear (splu(K)) / solve_linear](https://github.com/mdolab/OpenAeroStruct/blob/011f43c8b79af91c1bbb50e27b0a242b8f5f1b98/openaerostruct/structures/fem.py)
- Use in training: In implicit layers and differentiable sims, reuse the forward factorization with trans=1 for the backprop adjoint solve.
- Pitfalls: linearize calls lu_factor again - duplicate factorization for the same matrix (a cautionary example)

```
def solve_nonlinear(self, inputs, outputs):
    self.lu = lu_factor(inputs["mtx"])
    outputs["circulations"] = lu_solve(self.lu, inputs["rhs"])
def solve_linear(self, d_outputs, d_residuals, mode):
    if mode == "fwd": d_outputs[...] = lu_solve(self.lu, d_residuals[...], trans=0)
    else:             d_residuals[...] = lu_solve(self.lu, d_outputs[...], trans=1)
```

### [nasa/cea](../../analyses/nasa__cea.md)

- Evidence: [source/equilibrium.f90 · EqDerivatives_compute_derivatives](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/equilibrium.f90), [source/equilibrium.f90 · solve_multiple_rhs](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/equilibrium.f90)
- Use in training: Get equilibrium-property gradients over many input parameters accurately and quickly with one linear factorization instead of finite differences (re-solving per direction).
- Pitfalls: Implicit derivatives computed at a non-converged equilibrium state are inaccurate, so verification with check_closure_defect(||J*du/dx + Rx||) is recommended

```
call self%assemble_jacobian(solver, solution)
call self%assemble_Rx(solver, solution)
call solve_multiple_rhs(self%J, -self%Rx, self%dudx, ierr)
```

### [techwinder/flow5](../../analyses/techwinder__flow5.md)

- Evidence: [flow5-lib/analysis3d/panelanalysis.cpp · PanelAnalysis::LUfactorize / backSubUnitRHS](https://github.com/techwinder/flow5/blob/66031cf70c57454f56dd2be7add6d682f87eedd1/flow5-lib/analysis3d/panelanalysis.cpp)
- Use in training: Factorize once when solving several conditions with the same matrix.

