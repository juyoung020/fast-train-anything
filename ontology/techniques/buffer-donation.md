# donate_argnums reuses train-state and env-state buffers for outputs (no copies or double memory) (`buffer-donation`)

- Category: `memory-saving`
- Bottleneck: `memory-capacity`, `memory-roundtrip`
- Repositories: 3

Also known as: Reuse input buffers for outputs via donate_argnums / Reuse training state and env state buffers as outputs via donate_argnums (removes copies and double memory) / jit train_step with donate_argnames=("state",)

## Cases

### [google-research/kauldron](../../analyses/google-research__kauldron.md)

- Evidence: [kauldron/train/train_step.py · jax.jit donate_argnames state](https://github.com/google-research/kauldron/blob/b3b376acd02fce0270d53237e071e1cf65bf1d5a/kauldron/train/train_step.py)
- Use in training: Remove double state memory

### [google/brax](../../analyses/google__brax.md)

- Evidence: [brax/training/agents/ppo/train.py · reset_fn (donate_argnums=(0,)), training_epoch pmap(donate_argnums=(0,1))](https://github.com/google/brax/blob/e92ec419b7c03679733dd6d4f0a62ce9caa41125/brax/training/agents/ppo/train.py)
- Use in training: Donate large carries like tens of thousands of env states every call to avoid doubling VRAM
- Pitfalls: Using a donated input after the call errors; continue only via return values

```
reset_fn = jax.jit(reset_fn_donated_env_state, donate_argnums=(0,), keep_unused=True)
```

### [jax-ml/jax](../../analyses/jax-ml__jax.md)

- Evidence: [docs/buffer_donation.md · donate_argnums](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/docs/buffer_donation.md)
- Use in training: Donate params·opt_state·env state buffers each step to avoid 2x GPU memory usage.
- Pitfalls: Reusing a donated input after the call errors. Shape and dtype must match the output

```
params, state = jax.pmap(update_fn, donate_argnums=(0, 1))(params, state)
```

