# JIT the whole step (`jit-whole-step`)

- Category: `jit-compilation`
- Bottleneck: `host-sync`, `launch-overhead`, `memory-roundtrip`, `pcie-transfer`, `python-overhead`, `recompilation`
- Repositories: 18

Also known as: Anakin — if the env is JAX, the whole rollout+update is pmap+scan / Compute multi-step returns and V-trace errors via lax.scan(reverse), batch via vmap / Entire fixed-step RK4 rollout under lax.scan + jit, with only the scaled parameter vector as traced argument / Episode rollouts including the policy with lax.scan, then vmap over the MC-repeat and population axes / Graph merging and elementwise fusion with mx.compile + compile-result cache / Put the whole SCP iteration inside lax.while_loop and jit it once / The whole train(rng) returned by make_train (env included) under one jax.jit / Trace the whole function symbolically and run it as a C++ computation graph / Whole generation as one jitted lax.while_loop (no Python round trip per step); only stream mode jits per step / Whole training loop as a scan that calls eval_callback every eval_freq / Whole-step jit / Wrap rollout (generate_unroll), minibatch SGD and epochs in nested lax.scan and pmap a single training_epoch / Wrap the whole training/env step in a single jit / Wrapper step/reset under jax.jit(static_argnums=0) / eqx.filter_jit on one optimizer step (loss, gradient, update) / jit the whole rollout (action selection, env.step, metrics, reward) as a single lax.scan / mjx.step with jax.jit

## Cases

### [EdanToledo/Stoix](../../analyses/EdanToledo__Stoix.md)

- Evidence: [stoix/configs/arch/anakin.yaml · anakin architecture config](https://github.com/EdanToledo/Stoix/blob/8fff19c94a478c1e1ff75fbf10396d488aa25d70/stoix/configs/arch/anakin.yaml)
- Use in training: Use Anakin instead of Sebulba if the env can be moved to JAX

### [OpenSCvx/OpenSCvx](../../analyses/OpenSCvx__OpenSCvx.md)

- Evidence: [docs/UnderTheHood/batching_jit_grad.md · Problem.solve_jax](https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/docs/UnderTheHood/batching_jit_grad.md), [openscvx/algorithms/scvx/penalized_trust_region.py · PenalizedTrustRegion.step / converged](https://github.com/OpenSCvx/OpenSCvx/blob/ea57f6f982c57c7576e7d9d1b820efdafc58d19d/openscvx/algorithms/scvx/penalized_trust_region.py)
- Use in training: Reuse MPC inner loops and scenario sweeps after one jit
- Pitfalls: The while_loop path has no per-iteration logging, live output or wall-clock time_limit (separate from solve())
- Pitfalls: The jax.grad path is best-effort, untested by the docs' own admission. while_loop cannot be reverse-differentiated (inferred - needs a fixed-length scan)

```
fast_solve = jax.jit(problem.solve_jax)
```

### [PineTreeLabs/archimedes](../../analyses/PineTreeLabs__archimedes.md)

- Evidence: [src/archimedes/_core/_function/_compile.py · FunctionCache._compile](https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/src/archimedes/_core/_function/_compile.py), [docs/source/under-the-hood.md · Static arguments and caching section](https://github.com/PineTreeLabs/archimedes/blob/5a5b82dc3ee82547c58667f68179136a9d0e2914/docs/source/under-the-hood.md)
- Use in training: Bundle environment step, reward and observation into one compile to reduce Python round-trips
- Pitfalls: Small functions may gain nothing because of NumPy<->CasADi conversion overhead (stated in docs)
- Pitfalls: Pure functions only, and a Python if on a non-static argument gives unpredictable results

```
# under-the-hood.md
# There is some overhead involved in transferring data back and forth between NumPy and CasADi,
# so for very small functions you may not see much performance improvement ...
# beneficial to embed as much of your program as possible into a single `compile`
```

### [RobertTLange/gymnax](../../analyses/RobertTLange__gymnax.md)

- Evidence: [gymnax/experimental/rollout.py · RolloutWrapper.single_rollout (lax.scan), batch_rollout, population_rollout (vmap)](https://github.com/RobertTLange/gymnax/blob/031fcdc2d4eec0601318973014e7660b3ad739de/gymnax/experimental/rollout.py)
- Use in training: Evaluate ES/evolution-strategy fitness in a single jit call over population x repeats x steps

```
pop_rollout = jax.vmap(self.batch_rollout, in_axes=(None, 0))
batch_rollout = jax.vmap(self.single_rollout, in_axes=(0, None))
```

### [alphabench/aeroid](../../analyses/alphabench__aeroid.md)

- Evidence: [src/aeroid/autodiff.py · _JaxRollout.__init__](https://github.com/alphabench/aeroid/blob/3c876ee2068a672536b16abb009cce8c2c55052f/src/aeroid/autodiff.py)
- Use in training: In parameter identification and domain-randomization calibration, make the sim rollout a jit function tracing only parameters and reuse it every optimizer/sampler step.
- Pitfalls: A new instance is built per (grid, x0, output) combination, so changing that combination recompiles
- Pitfalls: Without jax_enable_x64, jax.numpy dynamics silently compute in float32 on the numpy path (module docstring warning)

```
_, trajectory = jax.lax.scan(interval, x0_j, (times_j, controls_j, dt_j))
...
self._states = jax.jit(states_fn)
self._outputs = jax.jit(outputs_fn)
self._jacobian = jax.jit(jax.jacfwd(outputs_fn))
```

### [arriemeijer-creator/AeroJAX](../../analyses/arriemeijer-creator__AeroJAX.md)

- Evidence: [solver/pure_functions/step.py · step_pure](https://github.com/arriemeijer-creator/AeroJAX/blob/9e4fa16d5faa7b711ed546be19afad5806562430/solver/pure_functions/step.py)
- Use in training: Make the env step a pure state->state function and jit it whole.
- Pitfalls: With verbose=True, print inside jit only fires at trace time

```
@jax.jit(static_argnames=['flow_type', 'advection_scheme', 'pressure_solver', 'les_model',
         'limiter', 'use_les', 'v_cycles', 'fast_mode', 'grid_type', 'verbose'])
def step_pure(state: SimState, mask, sdf, dx, dy, nu, U_inf, ...) -> SimState:
```

### [dynamicslab/hydrogym](../../analyses/dynamicslab__hydrogym.md)

- Evidence: [hydrogym/jax/env_core.py · LogWrapper.step](https://github.com/dynamicslab/hydrogym/blob/11cf5773b7c39cdf866bc8caf385a0612337ec07/hydrogym/jax/env_core.py)
- Use in training: jit the entire env step

### [google-deepmind/gemma](../../analyses/google-deepmind__gemma.md)

- Evidence: [gemma/gm/text/_sampler_loop.py · _sample_loop: jax.lax.while_loop(cond_fn, step_fn, state)](https://github.com/google-deepmind/gemma/blob/19e2a13999ba10b818ee128dfe33a8d50afa1684/gemma/gm/text/_sampler_loop.py)
- Use in training: LLM rollout generation as an on-device loop

### [google-deepmind/rlax](../../analyses/google-deepmind__rlax.md)

- Evidence: [rlax/_src/vtrace.py · vtrace: jax.lax.scan](https://github.com/google-deepmind/rlax/blob/036c859d6be16659db1dce7e4381431149a8eed3/rlax/_src/vtrace.py), [rlax/_src/multistep.py · lambda_returns](https://github.com/google-deepmind/rlax/blob/036c859d6be16659db1dce7e4381431149a8eed3/rlax/_src/multistep.py)
- Use in training: GAE/V-trace inside the jitted training step

### [google/brax](../../analyses/google__brax.md)

- Evidence: [brax/training/agents/ppo/train.py · training_epoch (lax.scan(training_step, length=num_training_steps_per_epoch)), jax.pmap(training_epoch, donate_argnums=(0,1))](https://github.com/google/brax/blob/e92ec419b7c03679733dd6d4f0a62ce9caa41125/brax/training/agents/ppo/train.py), [brax/training/acting.py · generate_unroll (lax.scan, jax.jit(f, donate_argnums=(0,)))](https://github.com/google/brax/blob/e92ec419b7c03679733dd6d4f0a62ce9caa41125/brax/training/acting.py)
- Use in training: One epoch = one device call. Host intervenes only for eval and logging
- Pitfalls: Python-side timing is meaningful only after metrics block_until_ready

```
(training_state, state, _), loss_metrics = jax.lax.scan(
    training_step, (training_state, state, key), (), length=num_training_steps_per_epoch)
training_epoch = jax.pmap(training_epoch, axis_name=_PMAP_AXIS_NAME, donate_argnums=(0, 1))
```

### [jax-ml/jax](../../analyses/jax-ml__jax.md)

- Evidence: [jax/_src/pjit.py · _cpp_pjit](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/jax/_src/pjit.py)
- Use in training: Bundle rollout, loss and update into one jit function so XLA can fuse them.
- Pitfalls: Splitting into many small jits loses fusion and adds dispatch overhead

### [keraJLi/rejax](../../analyses/keraJLi__rejax.md)

- Evidence: [src/rejax/algos/algorithm.py · Algorithm.train (eval_freq, eval_callback)](https://github.com/keraJLi/rejax/blob/d7510951b7a89ca8463cb2a6d18e21750ec454ff/src/rejax/algos/algorithm.py)
- Use in training: Evaluation too as an in-jit callback — removes host switches between training and eval

```
eval_callback: Callable = struct.field(pytree_node=False)
```

### [learnsyslab/crazyflow](../../analyses/learnsyslab__crazyflow.md)

- Evidence: [crazyflow/sim/sim.py · Sim.build_step_fn (jax.jit, static_argnames="n_steps")](https://github.com/learnsyslab/crazyflow/blob/e9d5f32243830e0c4d779fca11ee0e3051765486/crazyflow/sim/sim.py)
- Use in training: Make the whole env.step a single XLA program.
- Pitfalls: n_steps is static, so changing it recompiles

### [luchris429/purejaxrl](../../analyses/luchris429__purejaxrl.md)

- Evidence: [purejaxrl/ppo.py · make_train, train_jit = jax.jit(make_train(config))](https://github.com/luchris429/purejaxrl/blob/31756b197773a52db763fdbe6d635e4b46522a73/purejaxrl/ppo.py)
- Effect: claim: 10x vs CleanRL without vectorization; source: README.md; conditions: single training run
- Use in training: Whole training = one device call — zero CPU-GPU round trips and Python overhead
- Pitfalls: Hyperparameters are baked in as Python constants, so changing them recompiles

```
runner_state, traj_batch = jax.lax.scan(_env_step, runner_state, None, config["NUM_STEPS"])
_, advantages = jax.lax.scan(_get_advantages, ..., reverse=True, unroll=16)
runner_state, metric = jax.lax.scan(_update_step, runner_state, None, config["NUM_UPDATES"])
```

### [ml-explore/mlx](../../analyses/ml-explore__mlx.md)

- Evidence: [docs/src/usage/compile.rst · Basics of Compile](https://github.com/ml-explore/mlx/blob/245dac1470d9179e0de202fb14455556cbe539b4/docs/src/usage/compile.rst), [mlx/compile.cpp · compile](https://github.com/ml-explore/mlx/blob/245dac1470d9179e0de202fb14455556cbe539b4/mlx/compile.cpp)
- Use in training: Compile the whole policy-update step to turn elementwise ops into one Metal kernel
- Pitfalls: Recompiles when input shape, dtype or dimension count changes (docs) - beware of the shapeless option

```
Function compilation results in smaller graphs by merging common work
and fusing certain operations. ... MLX will cache compiled functions
```

### [sandialabs/pancax](../../analyses/sandialabs__pancax.md)

- Evidence: [pancax/optimizers.py · AbstractOptimizer.__init__ (self.single_step = eqx.filter_jit(self._single_step))](https://github.com/sandialabs/pancax/blob/177ad09eb23c84f166f8621e855e5dee20ee510b/pancax/optimizers.py)
- Use in training: Make the whole training step one jit.
- Pitfalls: The epoch loop is a Python for (Trainer.train) - one dispatch per step

### [tayalmanan28/MuJoCo-Tutorial](../../analyses/tayalmanan28__MuJoCo-Tutorial.md)

- Evidence: [examples/mjx_parallel.py · jit_step = jax.jit(mjx.step)](https://github.com/tayalmanan28/MuJoCo-Tutorial/blob/7cb080d2e68194576275880c825a4cea79b426e7/examples/mjx_parallel.py)
- Use in training: Bundle the whole physics step in one jit to remove Python dispatch
- Pitfalls: The first call compiles - notebook 07 excludes the first call from measurement

### [waymo-research/waymax](../../analyses/waymo-research__waymax.md)

- Evidence: [waymax/env/rollout.py · rollout (jax.lax.scan(_step, init_carry, xs=jnp.arange(rollout_num_steps)))](https://github.com/waymo-research/waymax/blob/a64dfec9be8576b60d9cecc94f406d9812d4a7d0/waymax/env/rollout.py)
- Use in training: Run evaluation rollouts to the end on the device without a Python loop
- Pitfalls: Computes all metrics and rewards at every step and stacks them in the output -> wasted memory and compute if not needed

```
carry, output = jax.lax.scan(_step, init_carry, xs=jnp.arange(rollout_num_steps))
```

