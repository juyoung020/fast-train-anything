# On reset swap in a cached first state and observation with jnp.where instead of reinitializing; true resets num_resets_per_eval times per eval period (`cached-first-state-autoreset`)

- Category: `training-loop`
- Bottleneck: `branch-divergence`, `wallclock-eval-cost`
- Repositories: 2

Also known as: On reset, swap in the stored first state/observation via jnp.where instead of re-initializing; true resets happen num_resets_per_eval times per eval period / Provide a separate variant without auto-reset (NoAutoReset) so the trainer chooses a reset pool or batched-reset strategy

## Cases

### [MichaelTMatthews/Craftax](../../analyses/MichaelTMatthews__Craftax.md)

- Evidence: [craftax/craftax/envs/craftax_symbolic_env.py · CraftaxSymbolicEnvNoAutoReset (name "Craftax-Symbolic-NoAutoReset-v1"), reset_env (generate_world)](https://github.com/MichaelTMatthews/Craftax/blob/d8499d3da008f21c8b67404aae72551c9b1d636a/craftax/craftax/envs/craftax_symbolic_env.py)
- Use in training: For environments with expensive resets, move auto-reset out of the env and swap in from a pool of pre-generated initial states
- Pitfalls: world_gen is heavy, so with a per-step select auto-reset (gymnax style) every env pays world-generation cost each step (inferred)

```
state = generate_world(_rng, params, self.static_env_params)
```

### [google/brax](../../analyses/google__brax.md)

- Evidence: [brax/envs/wrappers/training.py · AutoResetWrapper.step (first_pipeline_state, first_obs, where_done)](https://github.com/google/brax/blob/e92ec419b7c03679733dd6d4f0a62ce9caa41125/brax/envs/wrappers/training.py), [brax/training/agents/ppo/train.py · num_resets_per_eval](https://github.com/google/brax/blob/e92ec419b7c03679733dd6d4f0a62ce9caa41125/brax/training/agents/ppo/train.py)
- Use in training: In sims with costly resets, reset with one where; restore diversity via periodic re-resets and initial-condition pools
- Pitfalls: The same env always returns to the same initial state, reducing initial-condition diversity; periodically resample via num_resets_per_eval

```
pipeline_state = jax.tree.map(where_done, state.info['first_pipeline_state'], state.pipeline_state)
obs = jax.tree.map(where_done, state.info['first_obs'], state.obs)
```

