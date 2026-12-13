# Sparse Jacobians in chromatic-number (O(χ)) passes via graph coloring (SparseMatrixColorings) and DifferentiationInterface (`jacobian-coloring`)

- Category: `differentiation`
- Bottleneck: `algorithmic-complexity`, `memory-capacity`, `wallclock-eval-cost`
- Repositories: 10

Also known as: Column-color from the sparsity pattern alone and compress the Jacobian with as many JVPs as colors (the pattern is fixed, so reused for every evaluation) / Compute Jacobians and Hessians with few directional derivatives using sparsity tracing (SparseConnectivityTracer) + graph coloring / Compute sparse Jacobians in O(chi) passes by color count with graph coloring (SparseMatrixColorings) and DifferentiationInterface / Compute the sparse Jacobian with as many perturbations as colors using distance-2 graph coloring / Detect sparsity automatically from several randomly perturbed Jacobians -> forward, reverse and bidirectional (MNCO) coloring, turn coloring off if improvement is under 5 % / Driver-level full-Jacobian sparsity coloring (declare_coloring) enabled by default / Graph-color the columns for a known sparsity pattern and reconstruct the sparse Jacobian with as many JVPs as colors / Graph-color the full Jacobian sparsity pattern to group columns for simultaneous differentiation (declare_coloring) / Group independent columns by sparsity-pattern graph coloring (uni/star coloring) to reduce directional derivative count to the color count; forward/reverse chosen by ad_weight / Jacobians/Hessians via automatic sparsity detection + greedy-coloring forward AD

## Cases

### [JuliaControl/ModelPredictiveControl.jl](../../analyses/JuliaControl__ModelPredictiveControl.jl.md)

- Evidence: [src/controller/nonlinmpc.jl · DEFAULT_NONLINMPC_HESSIAN](https://github.com/JuliaControl/ModelPredictiveControl.jl/blob/6542fb7638d9ff793c30af873b38ed64c6716592/src/controller/nonlinmpc.jl)
- Use in training: Get block-sparse Jacobians of multiple-shooting trajectory optimization with as many JVPs as colors.
- Pitfalls: SingleShooting is dense so defaults to AutoForwardDiff; sparse backends pay off for multiple shooting/collocation

```
jacobian: AutoSparse (AutoForwardDiff, TracerSparsityDetector, GreedyColoringAlgorithm)
```

### [OpenMDAO/Aviary](../../analyses/OpenMDAO__Aviary.md)

- Evidence: [aviary/core/aviary_problem.py · AviaryProblem.add_driver (use_coloring=True default, driver.declare_coloring)](https://github.com/OpenMDAO/Aviary/blob/6d00a271db151abe465a7f121c61ee997e4fc350/aviary/core/aviary_problem.py)
- Use in training: In optimizations with many design variables and constraints, cut the number of linear solves down to the number of colors

```
if use_coloring:
    driver.declare_coloring(show_summary=False)
```

### [OpenMDAO/OpenMDAO](../../analyses/OpenMDAO__OpenMDAO.md)

- Evidence: [openmdao/utils/coloring.py · _DEF_COMP_SPARSITY_ARGS (num_full_jacs 3, tol 1e-25, perturb_size 1e-9, min_improve_pct 5)](https://github.com/OpenMDAO/OpenMDAO/blob/3cd7292f29081a26a671665c567658deaf98a5ed/openmdao/utils/coloring.py), [openmdao/utils/coloring.py · ColoringMeta._pct_improvement_good; bidirectional coloring (Minimum Nonzero Count Order)](https://github.com/OpenMDAO/OpenMDAO/blob/3cd7292f29081a26a671665c567658deaf98a5ed/openmdao/utils/coloring.py)
- Use in training: Automatically detect the sparsity of env and surrogate Jacobians (system identification, differentiable sim) to reduce the number of forward/reverse passes to the color count.
- Pitfalls: Sparsity is estimated from 3 random points, so an accidental zero can be mistaken for a structural zero - mitigated by the tol sweep (orders) option.
- Pitfalls: If the gain is small only the coloring overhead remains, so a minimum-improvement gate is used.

```
'num_full_jacs': 3,      # number of full jacobians to generate before computing sparsity
'perturb_size': 1e-9,    # size of input/output perturbation during generation of sparsity
'min_improve_pct': 5.,   # don't use coloring unless at least 5% decrease in number of solves
```

### [OpenMDAO/dymos](../../analyses/OpenMDAO__dymos.md)

- Evidence: [benchmark/benchmark_brachistochrone.py · p.driver.declare_coloring() (simul_derivs)](https://github.com/OpenMDAO/dymos/blob/daeee14c451694fc29f0f510457e2d5eac967efc/benchmark/benchmark_brachistochrone.py)
- Use in training: When getting a sparse Jacobian by FD or forward AD, evaluate only as many times as the color count.

### [OpenSCvx/OpenSCvx](../../analyses/OpenSCvx__OpenSCvx.md)

- Evidence: [openscvx/discretization/sparse_utils/sparse_jacobian.py · color_columns / _build_coloring_data / make_sparse_jacobian_fns](https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/openscvx/discretization/sparse_utils/sparse_jacobian.py)
- Use in training: Compute Jacobians of high-dimensional dynamics (linearized MPC, differentiable sim) with as many JVPs as colors instead of n
- Pitfalls: Greedy (first-fit) coloring does not guarantee the minimum color count. Coloring is a static (pre-compile) computation

```
# Instead of computing all n_x (or n_u) columns via jax.jacfwd, we use column graph
# coloring to determine the minimum number of directional derivatives (JVPs) needed
col_order = np.argsort(-pattern.sum(axis=0))
```

### [SciML/NonlinearSolve.jl](../../analyses/SciML__NonlinearSolve.jl.md)

- Evidence: [lib/NonlinearSolveBase/ext/NonlinearSolveBaseSparseMatrixColoringsExt.jl · select_fastest_coloring_algorithm](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveBase/ext/NonlinearSolveBaseSparseMatrixColoringsExt.jl), [lib/NonlinearSolveBase/src/jacobian.jl · construct_jacobian_cache](https://github.com/SciML/NonlinearSolve.jl/blob/af09fe98e09c526e259b0dbae7bc321163f65b2d/lib/NonlinearSolveBase/src/jacobian.jl)
- Use in training: Cuts implicit solves and sensitivity computation in large simulations with sparse Jacobians (grids, circuits, trusses) from O(N) to O(color count).
- Pitfalls: If the sparsity pattern (jac_prototype) is inaccurate or changes dynamically, missing nonzero elements can skew the Newton direction

```
if SciMLBase.has_colorvec(f)
    return ConstantColoringAlgorithm{ifelse(ADTypes.mode(ad) isa ADTypes.ReverseMode, :row, :column)}(prototype, f.colorvec)
end
return GreedyColoringAlgorithm(LargestFirst())
```

### [SciML/Optimization.jl](../../analyses/SciML__Optimization.jl.md)

- Evidence: [lib/OptimizationBase/src/OptimizationDISparseExt.jl · generate_sparse_adtype](https://github.com/SciML/Optimization.jl/blob/cd8bddaba55893b48c13eef799ff6ae89c23fc61/lib/OptimizationBase/src/OptimizationDISparseExt.jl)
- Use in training: For problems where the constraint Jacobian is banded/block sparse, such as trajectory optimization and MPC, run differentiation only as many times as the color count, not the column count.
- Pitfalls: Sparsity detection + coloring is itself expensive, so do it once and share it among cons_j/vjp/jvp
- Pitfalls: Cannot be combined with the Reactant compilation path (AutoSparse{AutoReactant} is rejected)

```
using SparseConnectivityTracer: TracerSparsityDetector
using SparseMatrixColorings: GreedyColoringAlgorithm
# The sparse Jacobian prep (sparsity detection + coloring) is the expensive part of this
# function, so it is built once here and shared between cons_j! and the products
```

### [casadi/casadi](../../analyses/casadi__casadi.md)

- Evidence: [casadi/core/sparsity_internal.cpp · SparsityInternal::uni_coloring, star_coloring, star_coloring2](https://github.com/casadi/casadi/blob/5bc2c4b99eb5253c74c45b10a0943359143ab867/casadi/core/sparsity_internal.cpp), [casadi/core/function_internal.cpp · ad_weight_ = 0.33, ad_weight_sp_ = 0.49](https://github.com/casadi/casadi/blob/5bc2c4b99eb5253c74c45b10a0943359143ab867/casadi/core/function_internal.cpp)
- Use in training: Compute dynamics Jacobians (implicit integration, differentiable sims) with JVPs equal to the color count rather than the column count.

### [mdolab/dafoam](../../analyses/mdolab__dafoam.md)

- Evidence: [src/adjoint/DAColoring/DAColoring.C · parallelD2Coloring](https://github.com/mdolab/dafoam/blob/0f9cd395cf822b5b2f03de26f21fbb488d1aea18/src/adjoint/DAColoring/DAColoring.C)
- Use in training: For system identification and MPC linearization that need a sparse Jacobian, perturb/JVP groups of columns at once through coloring.
- Pitfalls: More than 10000 colors is treated as an error (code comment)

### [pybamm-team/PyBaMM](../../analyses/pybamm-team__PyBaMM.md)

- Evidence: [packages/pybamm-rust/pybamm-core/src/coloring.rs · column coloring](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/src/coloring.rs), [packages/pybamm-rust/pybamm-core/tests/test_coloring_correctness.rs · coloring correctness test](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm-rust/pybamm-core/tests/test_coloring_correctness.rs)
- Use in training: Cut the Jacobian cost of implicit integration (stiff sims) from n to the number of colors

```
//! Column coloring that compresses a sparse Jacobian into few JVP passes.
//! Only the pattern is consulted, so a coloring stays valid for every evaluation.
```

