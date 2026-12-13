# Warm-start CG from the previous displacement each SIMP iteration; restart max-eigenvalue power iteration from the stored eigenvector (cold 8 -> warm 3) (`solver-warm-start`)

- Category: `warm-start-continuation`
- Bottleneck: `iteration-count`, `tail-latency`
- Repositories: 13

Also known as: Carry the boundary-layer solution across consecutive operating points, reinitialize only when needed / In parameter sweeps, use the previous equilibrium composition as the next point's initial guess (molesGuess) / Lower the initial barrier mu_init to start from a good initial guess / Reuse the basis and Hessian with SNOPT Hot start (restartDict) / Reuse the previous solution through MPC horizon rotation (rotate_vec_left, replaceStageCircular) / Store the previous solution in the result struct and use it as the initial value of the next solve / Use the previous call's solution as the next nlpsol/rootfinder initial value (per-variable on/off) / Use the previous solution (streamline positions) in the radial-equilibrium iteration as the next iteration's initial value / Use the previous solution as the next solve start (warmstart_backend_start_values) / Use the solution of the nearest already-solved operating point as the initial value / Warm-start CG from the previous displacement each SIMP iteration; the max-eigenvalue power iteration also restarts from the stored eigenvector (cold 8 -> warm 3) / Warm-start iterative pressure solve from the previous solution; stop gradients through tolerance and initial guess / Warm-start the active-set WLS control allocation with the previous solution (u_guess) and working set (W_init) + an iteration cap imax

## Cases

### [CNCKitchen/smartInfillGenerator](../../analyses/CNCKitchen__smartInfillGenerator.md)

- Evidence: [crates/filasim-core/src/mg.rs · Mg::solve_warm / refresh_lmax (LMAX_ITERS_COLD=8, LMAX_ITERS_WARM=3, eigvec)](https://github.com/CNCKitchen/smartInfillGenerator/blob/32e368c853caebdc530e6e50fc63ed5afdca7778/crates/filasim-core/src/mg.rs)
- Use in training: For consecutive similar problems (next sim step, next optimization iteration), start from the previous solution and spectrum estimate.
- Pitfalls: Power iteration approaches from below, so lmax gets a 1.1 safety margin. Underestimating makes Chebyshev diverge

### [CombustionToolbox/combustion_toolbox](../../analyses/CombustionToolbox__combustion_toolbox.md)

- Evidence: [+combustiontoolbox/+equilibrium/@EquilibriumSolver/equilibriumGibbs.m · molesGuess, equilibriumGuess](https://github.com/CombustionToolbox/combustion_toolbox/blob/fe1c1c68db50fbd5788c0d860366ce9357889685/+combustiontoolbox/+equilibrium/@EquilibriumSolver/equilibriumGibbs.m)
- Use in training: Start inner solves of consecutive steps from the previous solution
- Pitfalls: Zero-mole initial values diverge in log variables -> raised to a floor (tolMolesGuess)

```
molesGuess(molesGuess < obj.tolMolesGuess) = obj.tolMolesGuess;
[N, NP] = obj.equilibriumGuess(N, NP, A0_T(:, index0), muRT(index0), NatomE, index0, indexGas_0, indexIons, NG, molesGuess);
```

### [Simple-Robotics/aligator](../../analyses/Simple-Robotics__aligator.md)

- Evidence: [include/aligator/utils/mpc-util.hpp · rotate_vec_left](https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/include/aligator/utils/mpc-util.hpp), [include/aligator/core/traj-opt-problem.hpp · replaceStageCircular](https://github.com/Simple-Robotics/aligator/blob/124457545837ca2e7647a88e4e238bd7c11abc5f/include/aligator/core/traj-opt-problem.hpp)
- Use in training: Shift the solution by one slot each control step as the initial value to reduce MPC iterations

### [dynamicslab/hydrogym](../../analyses/dynamicslab__hydrogym.md)

- Evidence: [hydrogym/jax/solvers/channel_fd.py · ChannelFD._solve_bicgstab](https://github.com/dynamicslab/hydrogym/blob/11cf5773b7c39cdf866bc8caf385a0612337ec07/hydrogym/jax/solvers/channel_fd.py)
- Use in training: Start inner solves continuous across steps (pressure, contact) from the previous solution to cut iterations
- Pitfalls: With zero RHS lineax BiCGStab yields 0/0 NaN → wrapper returns 0 via where

```
atol = lax.stop_gradient(jnp.maximum(self.cfg.pressure_tol * jnp.linalg.norm(rhs.ravel()), _EPS_TINY))
p0 = lax.stop_gradient(p0)
```

### [infiniteopt/InfiniteOpt.jl](../../analyses/infiniteopt__InfiniteOpt.jl.md)

- Evidence: [src/backends.jl · warmstart_backend_start_values(backend::JuMPBackend)](https://github.com/infiniteopt/InfiniteOpt.jl/blob/127d68e7384cced3791371d5c44662a9b806eba8/src/backends.jl)
- Use in training: Carry trajectory optimization solutions across consecutive RL steps/episodes to cut iterations.
- Pitfalls: Must be called before modifying the model (docstring example 'call before making model updates').

### [jgillis/fatrop_demo](../../analyses/jgillis__fatrop_demo.md)

- Evidence: [fatrop_nlpsol.py · options["fatrop"] = {"mu_init": 0.1}](https://github.com/jgillis/fatrop_demo/blob/30a3bbb78bc451bc54b70c2b10a9917cf93afc50/fatrop_nlpsol.py)
- Use in training: In consecutive MPC/trajectory solves warm-started from the previous solution, also start the interior-point barrier small to cut iterations.
- Pitfalls: With a poor initial guess, lowering mu_init can instead stick to bounds and slow convergence (estimate)

### [jxjo/Xoptfoil2](../../analyses/jxjo__Xoptfoil2.md)

- Evidence: [src/fortran/xfoil_driver.f90 · run_op_points (xfoil_init_BL rule, reinitialize=.false.)](https://github.com/jxjo/Xoptfoil2/blob/5a10807f06662d1519bbfa1f995cc3f7f03a0016/src/fortran/xfoil_driver.f90)
- Use in training: For inner iterative solves in consecutive parameter sweeps/steps, use the previous solution as the initial value and reinitialize only on failure or direction change.

```
!   .false.   init will be done only
!             - at the first op_point
!             - when the flap angle is changed (new foil is set)
!             - when a point didn't converge
!             - when the direction of alpha or cl changes along op points
```

### [mdolab/pyoptsparse](../../analyses/mdolab__pyoptsparse.md)

- Evidence: [pyoptsparse/pySNOPT/pySNOPT.py · __call__ (Start Cold/Hot, restartDict)](https://github.com/mdolab/pyoptsparse/blob/bf14b60153468391c560cabf777c4097745aa7c0/pyoptsparse/pySNOPT/pySNOPT.py)
- Use in training: Reuse the previous solution's working set and Hessian in MPC and continuation optimization.
- Pitfalls: Error if Start=Hot but there is no restartDict

### [nasa/condor](../../analyses/nasa__condor.md)

- Evidence: [src/condor/solvers/casadi_warmstart_wrapper.py · CasadiWarmstartWrapperBase.update_guess](https://github.com/nasa/condor/blob/272b8d5c86e49f8fa5682433fca2d3ea6a3b3808/src/condor/solvers/casadi_warmstart_wrapper.py)
- Use in training: When an outer optimization (design, policy) repeatedly calls an inner solve (trim, equilibrium), feed the previous solution as the initial value to cut inner iterations.
- Pitfalls: Because the flag is per variable, only some variables can be warm-started. If parameters change a lot, the previous solution is actually a bad initial value

```
def update_guess(self, run_p):
    x0 = self.init_var(run_p)
    if self.any_warm_start and self.last_x is not None:
        for idx, warm_start in enumerate(self.warm_start):
            if warm_start:
                x0[idx] = self.last_x[idx]
    return x0
```

### [nasa/turbo-design](../../analyses/nasa__turbo-design.md)

- Evidence: [turbodesign/solve_radeq.py · adjust_streamlines](https://github.com/nasa/turbo-design/blob/4be23d16d82d7d7264821f038937ba233cac7204/turbodesign/solve_radeq.py)
- Use in training: Reuse the previous converged solution as the initial value across consecutive design points and episodes.

```
new_percent_streamline = interp1d(row.massflow,row.percent_hub_shroud)(massflow_fraction[1:-1])
row.percent_hub_shroud[1:-1] = new_percent_streamline
```

### [paparazzi/paparazzi](../../analyses/paparazzi__paparazzi.md)

- Evidence: [sw/airborne/math/wls/wls_alloc.c · wls_alloc(WLS_p, B, u_guess, W_init, imax)](https://github.com/paparazzi/paparazzi/blob/ce78ac50bb9aeddd46d1895672ca706d53cc5207/sw/airborne/math/wls/wls_alloc.c)
- Use in training: When keeping the control-allocation QP after the policy output inside the environment, reuse the previous step's solution and active set and bound the worst-case time with an iteration cap
- Pitfalls: Hitting imax ends with a non-optimal solution (traded for a real-time guarantee)

```
void wls_alloc(struct WLS_t* WLS_p, float **B, float *u_guess, float *W_init, int imax) {
  if (!imax) imax = 100;
  ...
  while (iter++ < imax) {
```

### [stack-of-tasks/pinocchio](../../analyses/stack-of-tasks__pinocchio.md)

- Evidence: [include/pinocchio/src/algorithm/solvers/admm-solver.hxx · // -- retrieve warmstart from results, then reset results](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/src/algorithm/solvers/admm-solver.hxx), [include/pinocchio/src/algorithm/solvers/admm-solver.hxx · ws.delassus_largest_eigenvalue (has_value cache)](https://github.com/stack-of-tasks/pinocchio/blob/eed988227087a876e9c4a1af008e0fd5720a1093/include/pinocchio/src/algorithm/solvers/admm-solver.hxx)
- Use in training: Reusing contact-force and eigenvalue estimates between consecutive steps cuts iterations per sim step
- Pitfalls: If the contact set changes, the previous solution can actually be a bad initial value (inferred)

### [turbo-sim/turboflow](../../analyses/turbo-sim__turboflow.md)

- Evidence: [turboflow/axial_turbine/performance_analysis.py · find_closest_operation_point](https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/turboflow/axial_turbine/performance_analysis.py), [turboflow/axial_turbine/performance_analysis.py · get_operation_point_distance](https://github.com/turbo-sim/turboflow/blob/cd4b28be47ede0922389490ee755e9b26c9fb964/turboflow/axial_turbine/performance_analysis.py)
- Use in training: In batches that sweep the configuration space like continuation (trim tables, curriculum initial-condition pools), using the nearest solution as the initial value greatly cuts Newton iterations
- Pitfalls: Distance computation does a linear search over all previous points (O(n^2) cumulative) - a KD-tree is needed for maps of thousands of points (inferred)
- Pitfalls: Normalization per unit is hard-coded, such as dividing angles by 90 degrees

```
if key == "alpha_in":
    deviation = np.abs(value_1 - value_2) / 90
else:
    max_val = max(abs(value_1), abs(value_2), delta)
    deviation = abs(value_1 - value_2) / max_val
return np.linalg.norm(deviation_array)
```

