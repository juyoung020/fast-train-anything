# where/masks for resets and multi-rate updates (`mask-instead-of-branch`)

- Category: `divergence`
- Bottleneck: `branch-divergence`, `host-sync`, `python-overhead`, `tail-latency`
- Repositories: 9

Also known as: Compute reset_env together at every step and lax.select by done - branch-free auto-reset / Cost judgment with torch.where masks instead of branches / Fill history buffer on first push on device with torch.where(out=) instead of boolean indexing / Hold converged stations' values with np.where and terminate early when all converge / Masked reset (jnp.where) + control rate via step-counter mask / Metropolis accept/reject with masks / Set _reset_mask from env_idx to reinitialize only those envs (partial reset), with per-env batched RNG seeds / Wrapping AutoResetWrapper lax.cond in VmapWrapper turns it into a batched select (computes both branches) / reset(env_mask) initializes only selected envs, others keep last measurements

## Cases

### [PKU-Alignment/safety-gymnasium](../../analyses/PKU-Alignment__safety-gymnasium.md)

- Evidence: [safety_gymnasium/tasks/safe_isaac_gym/envs/tasks/ShadowHandOver_Safe_joint.py · compute_cost](https://github.com/PKU-Alignment/safety-gymnasium/blob/ae966e511b9927f06b39c727ca5c650136a4e696/safety_gymnasium/tasks/safe_isaac_gym/envs/tasks/ShadowHandOver_Safe_joint.py)
- Use in training: Use where for conditional signals in batched environments

### [RobertTLange/gymnax](../../analyses/RobertTLange__gymnax.md)

- Evidence: [gymnax/environments/environment.py · Environment.step (obs_re, state_re = self.reset_env; jax.lax.select(done, x, y))](https://github.com/RobertTLange/gymnax/blob/031fcdc2d4eec0601318973014e7660b3ad739de/gymnax/environments/environment.py)
- Use in training: Remove the done branch in vmapped envs so all envs follow the same instruction flow
- Pitfalls: If resets are expensive, computing the reset every step is wasteful - consider a brax-style first-state cache or throttling reset frequency
- Pitfalls: info["final_observation"] must be used for bootstrapping

```
obs_re, state_re = self.reset_env(key_reset, params)
state = jax.tree.map(lambda x, y: jax.lax.select(done, x, y), state_re, state_st)
info = {**info, "final_observation": obs_st}
```

### [Setuav/PyThrust](../../analyses/Setuav__PyThrust.md)

- Evidence: [pythrust/propeller/bem.py · solve_stations (np.where(active, ...))](https://github.com/Setuav/PyThrust/blob/2cf072e0457d9824e4ba0797fa828ce1e2243ae0/pythrust/propeller/bem.py)
- Use in training: Batched iterative solvers use mask updates + any() early termination instead of per-element branches.

### [google-deepmind/mujoco_playground](../../analyses/google-deepmind__mujoco_playground.md)

- Evidence: [third_party/reaf_sim/docs/user_guide/device_layer.rst · Reset (env_mask)](https://github.com/google-deepmind/mujoco_playground/blob/6f0fd184bcc6e14d2cc30cb14a64b3fb0a16c918/third_party/reaf_sim/docs/user_guide/device_layer.rst)
- Use in training: Partial reset via mask

### [haosulab/ManiSkill](../../analyses/haosulab__ManiSkill.md)

- Evidence: [mani_skill/envs/sapien_env.py · BaseEnv.reset (self.scene._reset_mask[env_idx] = True)](https://github.com/haosulab/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/envs/sapien_env.py), [mani_skill/envs/sapien_env.py · _set_episode_rng (BatchedRNG)](https://github.com/haosulab/ManiSkill/blob/62ff3a5896b4d5b4cf0ac4c8d79afe600c9404a3/mani_skill/envs/sapien_env.py)
- Use in training: Reset only finished envs while the rest keep running
- Pitfalls: numpy-based batched RNG keeps GPU/CPU sim results identical, at the cost of host RNG generation

### [instadeepai/jumanji](../../analyses/instadeepai__jumanji.md)

- Evidence: [jumanji/wrappers.py · AutoResetWrapper.step (jax.lax.cond(timestep.last(), self._auto_reset, ...)), VmapWrapper](https://github.com/instadeepai/jumanji/blob/be60de60db789cb708224523ced5271294584a6a/jumanji/wrappers.py)
- Use in training: Order wrappers as Vmap(AutoReset(env)) and measure reset cost to confirm computing both paths is affordable
- Pitfalls: cond under vmap becomes select, so the reset path runs for all envs every step (JAX semantics) — costly if reset is expensive
- Pitfalls: Terminal observation stored in extras["next_obs"] (for truncation bootstrapping)

```
state, timestep = jax.lax.cond(timestep.last(), self._auto_reset,
    lambda s, t: (s, self._maybe_add_obs_to_extras(t)), state, timestep)
```

### [isaac-sim/IsaacLab](../../analyses/isaac-sim__IsaacLab.md)

- Evidence: [source/isaaclab/isaaclab/utils/buffers/circular_buffer.py · CircularBuffer.append ("branchless backfill")](https://github.com/isaac-sim/IsaacLab/blob/fc1f5ea4b6066913c85529761e748186f255189b/source/isaaclab/isaaclab/utils/buffers/circular_buffer.py)
- Use in training: Avoid any()/boolean indexing in observation history and delay buffers

```
# branchless backfill: boolean-mask indexing and an any() gate both synchronize
# the stream; torch.where(out=...) stays on-device
torch.where(mask, data.unsqueeze(0), self._buffer, out=self._buffer)
```

### [learnsyslab/crazyflow](../../analyses/learnsyslab__crazyflow.md)

- Evidence: [crazyflow/utils.py · pytree_replace / broadcast_mask](https://github.com/learnsyslab/crazyflow/blob/e9d5f32243830e0c4d779fca11ee0e3051765486/crazyflow/utils.py), [crazyflow/sim/functional.py · controllable (steps, freq)](https://github.com/learnsyslab/crazyflow/blob/e9d5f32243830e0c4d779fca11ee0e3051765486/crazyflow/sim/functional.py)
- Use in training: Replace only finished-episode worlds via where, and run low-rate control inside the same jit with a step-counter mask.

### [nasa/SMCPy](../../analyses/nasa__SMCPy.md)

- Evidence: [smcpy/mcmc/vector_mcmc.py · VectorMCMC._perform_mcmc_step](https://github.com/nasa/SMCPy/blob/0dac0a73e678a6a106950d7344b79bac07ce01ea/smcpy/mcmc/vector_mcmc.py)
- Use in training: Replace per-entity branches (reset, accept) with where so the whole batch follows the same path

