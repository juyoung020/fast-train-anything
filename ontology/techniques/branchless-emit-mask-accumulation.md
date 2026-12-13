# MultiSteps: accumulate k mini-steps without Python branches, selecting state via emit-mask multiply and jnp.where (`branchless-emit-mask-accumulation`)

- Category: `training-loop`
- Bottleneck: `host-sync`, `memory-capacity`, `recompilation`
- Repositories: 1

Also known as: MultiSteps accumulates k ministeps without Python branches, selecting state via emit-mask multiply and jnp.where, configurable accumulator dtype, buffer reuse by avoiding closures

## Cases

### [google-deepmind/optax](../../analyses/google-deepmind__optax.md)

- Evidence: [optax/transforms/_accumulation.py · MultiSteps.update](https://github.com/google-deepmind/optax/blob/c285edbf5f66c6a99758dda3e8a75513b6dd1cc5/optax/transforms/_accumulation.py)
- Use in training: One compiled graph handles accumulate/apply with no per-step recompilation or host branching.
- Pitfalls: inner optimizer update is computed every ministep (result discarded); wasteful for expensive optimizers (Muon, Shampoo)
- Pitfalls: skip path builds only output shapes via jax.eval_shape for a zero update
- Pitfalls: passing every_k_schedule as a function lets k change during training

```
emit = state.mini_step == (k_steps - 1)
inner_opt_state=jax.tree.map(
    lambda st, nst: jnp.astype(jnp.where(emit, nst, st), st.dtype), ...)
acc_grads=jax.tree.map(lambda ga: jnp.astype((1 - emit) * ga, self._accumulator_dtype), acc_grads)
final_updates = jax.tree.map(lambda ga: emit * ga, final_updates)
```

