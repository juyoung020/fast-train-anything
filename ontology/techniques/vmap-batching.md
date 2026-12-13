# Batch the entity axis with vmap (`vmap-batching`)

- Category: `vectorization`
- Bottleneck: `iteration-count`, `low-occupancy`, `python-overhead`, `recompilation`
- Repositories: 15

Also known as: Angle-of-attack sweep as vmap slots + NamedSharding, warm-started from the previous point's solution, dropping finished slots with one recompilation / Batch over the entity axis with vmap / Batch the whole analysis by vmapping the load-case axis (density, speed, gust length, intensity) / Build the initial-state batch with vmap and vmap the step too / Evaluate all particles in one model call / Evaluate weak-form integrals and constitutive laws with a double vmap over elements x quadrature points / Integrate many drones at once with batched tensors along the entity axis / Put the aircraft axis as a tensor batch dimension and integrate in bulk with PyTorch operations / The JAX solver parallelizes multiple inputs with vmap on GPU and asyncio tasks on CPU, caching compiled solves per model / Vectorize transition, reward and observation of functional envs (FuncEnv) with jax.vmap / is_vectorized models bundle several samples as columns and call next_state once / vmap (implemented serially with scan internally) / vmap dynamics and Jacobians over the decision-node axis, and vmap solve_jax over the problem axis / vmap per aircraft/missile, vmap per environment / vmap reset/step in the Gymnax wrapper

## Cases

### [Farama-Foundation/Gymnasium](../../analyses/Farama-Foundation__Gymnasium.md)

- Evidence: [gymnasium/envs/functional_jax_env.py · FunctionalJaxVectorEnv.__init__ (self.func_env.transform(jax.vmap))](https://github.com/Farama-Foundation/Gymnasium/blob/87e6a07ddda432501f58c50c830cd0c6bb68f19b/gymnasium/envs/functional_jax_env.py), [gymnasium/envs/phys2d/cartpole.py · CartPoleFunctional](https://github.com/Farama-Foundation/Gymnasium/blob/87e6a07ddda432501f58c50c830cd0c6bb68f19b/gymnasium/envs/phys2d/cartpole.py)
- Use in training: Written as pure functional state transitions, the whole rollout can be compiled with vmap, jit and scan.
- Pitfalls: the step itself is a Python function call - host round trips remain unless the whole training loop is jitted

### [ImperialCollegeLondon/FENIAX](../../analyses/ImperialCollegeLondon__FENIAX.md)

- Evidence: [feniax/intrinsic/dynamicShard.py · main_20g21_3 (main_vmap = jax.vmap(_main_20g21_3))](https://github.com/ImperialCollegeLondon/FENIAX/blob/710b94981eb4e0101a35a6953b5c243219f16be4/feniax/intrinsic/dynamicShard.py)
- Effect: claim: 512 gust cases in 38 s (A100); source: README.md; conditions: FP64
- Use in training: Run hundreds of sims differing only in env parameters (density, wind speed, etc.) at once via vmap to produce domain-randomized rollouts.
- Pitfalls: vmapping an adaptive-step ODE makes the whole batch follow the slowest case's step count (inferred)

```
def _main_20g21_3(inp):
    rho_inf, u_inf, gust_length, gust_intensity = inp[0], inp[1], inp[2], inp[3]
    ...
    sol = eqsolver(dq_dynamic.dq_20g21, dq_args, config.system.solver_settings, q0=q0, ...)
main_vmap = jax.vmap(_main_20g21_3)
results = main_vmap(inputs)
```

### [OpenSCvx/OpenSCvx](../../analyses/OpenSCvx__OpenSCvx.md)

- Evidence: [openscvx/discretization/linearize_discretize.py · LinearizeDiscretize.get_solver](https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/openscvx/discretization/linearize_discretize.py), [docs/UnderTheHood/batching_jit_grad.md · jax.vmap(problem.solve_jax)](https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/docs/UnderTheHood/batching_jit_grad.md)
- Use in training: Generate many expert demonstrations and initial conditions from trajectory optimization in one batched call (imitation-learning data, curriculum)

```
A_fn = jax.jacfwd(dynamics.f, argnums=0)
f_vmapped = jax.vmap(dynamics.f, in_axes=(0, 0, 0, None))
A_vmapped = jax.vmap(A_fn, in_axes=(0, 0, 0, None))
```

### [PineTreeLabs/archimedes](../../analyses/PineTreeLabs__archimedes.md)

- Evidence: [src/archimedes/_core/_function/_control_flow.py · vmap](https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/_core/_function/_control_flow.py)
- Use in training: For API convenience. Massively parallel environments need a separate JAX/GPU backend
- Pitfalls: vmap is a serial iteration over scan (fold), not parallel SIMD/threads - do not expect batch-throughput gains

```
# when the arrays are "raveled" we can scan over inputs/outputs efficiently
# Split the arguments into fixed (in_axes = None) and mapped (in_axes != None)
# This way we don't have to scan over the fixed data, only the mapped args
```

### [dynamicslab/hydrogym](../../analyses/dynamicslab__hydrogym.md)

- Evidence: [hydrogym/jax/env_core.py · self.step = jax.vmap(self._env.step, in_axes=(0, 0, 0, None))](https://github.com/dynamicslab/hydrogym/blob/11cf5773b7c39cdf866bc8caf385a0612337ec07/hydrogym/jax/env_core.py)
- Use in training: Batch many JAX fluid envs together

### [giovannicatalani/jax-rans](../../analyses/giovannicatalani__jax-rans.md)

- Evidence: [src/jaxrans/sweep.py · sweep (warm_start)](https://github.com/giovannicatalani/jax-rans/blob/f3e67e8042f6993f1f1fccf4c7dc5b788c7f97c9/src/jaxrans/sweep.py)
- Use in training: Batch sims of multiple conditions into one executable and drop converged entities from the batch (per-entity-early-exit variant).
- Pitfalls: Finished slots keep consuming compute → shrink the batch and recompile (once).

### [jax-ml/jax](../../analyses/jax-ml__jax.md)

- Evidence: [jax/_src/api.py · vmap](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/jax/_src/api.py)
- Use in training: vmap a single-env step function to run thousands of envs at once.

### [nasa/SMCPy](../../analyses/nasa__SMCPy.md)

- Evidence: [smcpy/mcmc/vector_mcmc.py · VectorMCMC._perform_mcmc_step](https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/mcmc/vector_mcmc.py), [README.md · model(params) — params[:, [0]] * x + params[:, [1]]](https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/README.md)
- Use in training: Bundle policy and reward parameter candidates along the entity axis to evaluate in one sim call and handle accept/reject with np.where masks
- Pitfalls: The user model must accept a (particle count, parameters) array and return a (particle count, outputs) array - no gain for loop-style models

```
new_inputs = self.proposal(inputs, cov)
new_log_priors = self.evaluate_log_priors(new_inputs)
new_log_like = self._eval_log_like_if_prior_nonzero(new_log_priors, new_inputs)
...
inputs = np.where(rejected, inputs, new_inputs)
```

### [nasa/progpy](../../analyses/nasa__progpy.md)

- Evidence: [src/progpy/prognostics_model.py · is_vectorized](https://github.com/nasa/progpy/blob/69d625fff76f554f83b43f4f3cc55d6b59eb0f0f/src/progpy/prognostics_model.py), [src/progpy/predictors/monte_carlo.py · # Non-vectorized prediction (while loop per sample)](https://github.com/nasa/progpy/blob/69d625fff76f554f83b43f4f3cc55d6b59eb0f0f/src/progpy/predictors/monte_carlo.py)
- Use in training: Do MC rollouts with a model vectorized over the sample axis.
- Pitfalls: The default path of the MonteCarlo predictor is a per-sample Python loop (non-vectorized) - a bottleneck at large sample counts (inferred).

### [pybamm-team/PyBaMM](../../analyses/pybamm-team__PyBaMM.md)

- Evidence: [packages/pybamm/src/pybamm/solvers/jax_solver.py · JaxSolver._integrate (_cached_solves, platform branch)](https://github.com/pybamm-team/PyBaMM/blob/c2e78cda5522f70582eadf8e854f9594f15bf922/packages/pybamm/src/pybamm/solvers/jax_solver.py)
- Use in training: Choose the batching strategy by device type (CPU threads / GPU vmap)
- Pitfalls: The code acknowledges via a branch that the best batching method differs per device

```
elif platform.startswith("cpu"):
    # cpu execution runs faster when multithreaded
elif platform.startswith(("gpu", "tpu", "metal")):
    # gpu execution runs faster when parallelised with vmap
```

### [sandialabs/pancax](../../analyses/sandialabs__pancax.md)

- Evidence: [pancax/physics_kernels/base.py · element_pp.constitutive_method (vmap(vmap(func, ...), ...))](https://github.com/sandialabs/pancax/blob/177ad09eb23c84f166f8621e855e5dee20ee510b/pancax/physics_kernels/base.py)
- Use in training: Express per-grid and per-particle physical quantities with two layers of vmap, with no loops.

### [spencerfolk/rotorpy](../../analyses/spencerfolk__rotorpy.md)

- Evidence: [rotorpy/vehicles/multirotor.py · BatchedMultirotor._s_dot_fn](https://github.com/spencerfolk/rotorpy/blob/40b09697a6a1596d404a67f459941d46a39eedd3/rotorpy/vehicles/multirotor.py), [rotorpy/vehicles/multirotor.py · BatchedMultirotorParams](https://github.com/spencerfolk/rotorpy/blob/40b09697a6a1596d404a67f459941d46a39eedd3/rotorpy/vehicles/multirotor.py)
- Effect: claim: 25x versus sequential at >1000 drones on CPU; source: README.md; conditions: All drones on the same trajectory, dopri5
- Use in training: Build the training environment from (N,.) tensor operations instead of a one-drone loop so the whole VecEnv advances with one tensor call
- Pitfalls: It is a separate class with a hand-added batch axis rather than vmap, so code is duplicated with the sequential version (compensated by equivalence tests)
- Pitfalls: Per-drone parameters are tensorized by list comprehension (initialization cost, one-time)

```
R = roma.unitquat_to_rotmat(state['q'][idxs]).double()
rotor_accel = (1 / self.params.tau_m[idxs]) * (cmd_rotor_speeds - rotor_speeds)
M_force = -torch.einsum('bijk, bik->bj', self.params.rotor_geometry_hat_maps[idxs], T + H)
```

### [tayalmanan28/MuJoCo-Tutorial](../../analyses/tayalmanan28__MuJoCo-Tutorial.md)

- Evidence: [examples/mjx_parallel.py · jax.vmap(lambda vel: mjx_data.replace(qvel=vel))](https://github.com/tayalmanan28/MuJoCo-Tutorial/blob/7cb080d2e68194576275880c825a4cea79b426e7/examples/mjx_parallel.py), [tutorial/07_mjx.ipynb · batched_step = jax.vmap(mjx.step, in_axes=(None, 0))](https://github.com/tayalmanan28/MuJoCo-Tutorial/blob/7cb080d2e68194576275880c825a4cea79b426e7/tutorial/07_mjx.ipynb)
- Use in training: Step thousands of environments at once with shared model (in_axes=None) + batched data
- Pitfalls: The notebook recommends "Ideal batch size 1024-8192" (no measurement basis)

### [xuecy22/AeroPlanax](../../analyses/xuecy22__AeroPlanax.md)

- Evidence: [envs/aeroplanax.py · step_sim_fn (jax.vmap(fighterplane.update, in_axes=(0,0,None)), jax.vmap(missile.update))](https://github.com/xuecy22/AeroPlanax/blob/40fe2dd8768a133e5adec9648f91b79617950970/envs/aeroplanax.py), [train_heading.py · _env_step (jax.vmap(env.step))](https://github.com/xuecy22/AeroPlanax/blob/40fe2dd8768a133e5adec9648f91b79617950970/train_heading.py)
- Use in training: Batch multiple agents with a double vmap over the agent axis and the environment axis.

### [xuecy22/NeuralPlane](../../analyses/xuecy22__NeuralPlane.md)

- Evidence: [envs/models/F16_model.py · F16Model.update](https://github.com/xuecy22/NeuralPlane/blob/29e67605c5338d5170a3a927c47d18c125a02590/envs/models/F16_model.py), [envs/models/F16/F16_dynamics.py · F16Dynamics.forward / nlplant](https://github.com/xuecy22/NeuralPlane/blob/29e67605c5338d5170a3a927c47d18c125a02590/envs/models/F16/F16_dynamics.py)
- Use in training: The basic form of first-stage GPU parallelization (tensor batch). The next stage is jit/megakernel.
- Pitfalls: Eager execution so a kernel launch per operation - no kernel fusion or CUDA graph

```
self.s = odeint(self.dynamics, torch.hstack((self.s, self.u)),
                torch.tensor([0., self.dt], device=self.device),
                method=self.solver)[1, :, :self.num_states]
```

