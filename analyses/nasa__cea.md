# nasa/cea analysis

- Repository: https://github.com/nasa/cea
- Analyzed commit: `62ecfcc64ce9b87461417c42b0aef437a77864eb`
- Relevance: `core`
- Field: `propulsion-thermo`, `rocketry`, `math-optimization`

## Summary

A repository that fully reimplements NASA's classic chemical-equilibrium analysis code CEA as a modern Fortran 2008 library with C/Cython/Python/MATLAB/Excel APIs. It reduces chemical-equilibrium free-energy minimization problems with hundreds to about 2,000 species to a small Newton system the size of the element space, and contains key numerical-optimization techniques such as workspace and warm-start seed reuse, differentiable sigmoid gates, and implicit differentiation with a single factorization and multiple right-hand sides.

## Key performance techniques

### 1. Newton solve reduced to the element space (`reduced-element-space-newton`)
- Evidence: [`source/equilibrium.f90`](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/equilibrium.f90) (`EqSolver_assemble_matrix`, `EqSolver_solve`)
- The change Δln(n_j) in the concentrations of all gas species is analytically eliminated in terms of the element Lagrange multipliers π_i, total moles, and the temperature change, so the linear system size is reduced from the total number of species to `number of elements + number of active condensed phases + number of state constraints`. Partial slices (`:num_eqn, :num_eqn+1`) of a preallocated `soln%G` buffer are reused in place.

### 2. Warm-start seed preservation and rollback on non-convergence (`warm-start-seed-rollback`)
- Evidence: [`source/equilibrium.f90`](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/equilibrium.f90) (`EqSolver_solve`, `EqSolution_save_seed`, `EqSolution_restore_seed`), [`source/rocket.f90`](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/rocket.f90) (`RocketSolution`)
- The `EqSolution` object is reused across sweeps and rocket-nozzle stations, but if the previous solve failed it is automatically restored to the saved last stable seed (`T_seed`, `n_seed`, `nj_seed`, `is_active_seed`) and only the temporary step history is reset (`EqSolution_reset_iteration_state`).

### 3. Smooth log-concentration sigmoid gate (`smooth-log-concentration-gating`) & implicit differentiation with a single factorization and multiple right-hand sides (`factor-apply-split`)
- Evidence: [`source/equilibrium.f90`](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/equilibrium.f90) (`sigmoid_stable`, `compute_nj_effective`, `EqDerivatives_compute_derivatives`, `solve_multiple_rhs`)
- The `smooth_truncation` option replaces the hard cutoff of trace species with an overflow-free sigmoid gate, and `g'/g = (1-g)/width` analytic limit expressions prevent underflow NaN. After convergence, `J*du/dx = -Rx` is solved with a single scaled-partial-pivoting LU factorization (`solve_multiple_rhs`), giving the total derivatives for all input directions at once.

### 4. Log-space analytic damped Newton (`log-space-damped-newton`)
- Evidence: [`source/equilibrium.f90`](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/equilibrium.f90) (`EqSolver_compute_damped_update_factor`)
- Concentrations, temperature and total moles are updated in log space, and the `lambda = min(1, lambda1, lambda2)` damping factor suppresses abrupt jumps, keeping positivity and stability without extra backtracking evaluations.

### 5. Horner-form `elemental` thermodynamic fits (`horner-elemental-thermo-fit`) & precompiled binary DB (`precompiled-binary-thermo-db`)
- Evidence: [`source/fits.f90`](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/fits.f90) (`calc_cp`, `calc_enthalpy`, `calc_gibbs_energy`), [`source/database_compile.f90`](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/database_compile.f90) (`compile_thermo_database`, `compile_transport_database`)
- The 9-coefficient thermodynamic polynomials are evaluated without powers, as a `elemental` Horner expression taking a shared `logT`, and the ASCII DB of about 2,000 species is precompiled into a `thermo.lib`/`trans.lib` binary file at build time.

## Verification and anti-patterns

- Verification: [`source/bind/python/tests/test_rp1311_samples.py`](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/bind/python/tests/test_rp1311_samples.py) (comparison with the NASA RP-1311 standard example `rel=1e-5`), [`source/bind/python/tests/test_reuse_solution.py`](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/bind/python/tests/test_reuse_solution.py) (solution-reuse consistency `rtol=1e-6`), and `EqDerivatives_check_closure_defect` residual checks and finite-difference comparisons are built in.
- Anti-patterns:
  1. [`source/mixture.f90`](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/mixture.f90) `mixture_calc_thermo` calls the five property functions separately for each species, duplicating the temperature-interval search and the `calc_cp`/`calc_enthalpy`/`log(T)` computation (also recorded as `TODO` in the code).
  2. [`source/equilibrium.f90`](https://github.com/nasa/cea/blob/62ecfcc64ce9b87461417c42b0aef437a77864eb/source/equilibrium.f90) `gauss` and `solve_multiple_rhs` eliminate a column-major Fortran array with a row-direction inner loop.
