# Batch physics parameters (System) along the env axis and vmap via in_axes: per-env mass/friction in one kernel (`vmap-domain-randomization`)

- Category: `env-vectorization`
- Bottleneck: `python-overhead`
- Repositories: 2

Also known as: Batch physics parameters (System) along the env axis and vmap via in_axes; per-env mass/friction in one kernel / Take env parameters as an argument separate from state and vmap over the seed axis and parameter axis (meta-RL, randomization)

## Cases

### [RobertTLange/gymnax](../../analyses/RobertTLange__gymnax.md)

- Evidence: [README.md · jax.vmap(env.step, in_axes=(None, 0, 0, 0))](https://github.com/RobertTLange/gymnax/blob/031fcdc2d4eec0601318973014e7660b3ad739de/README.md), [gymnax/environments/environment.py · Environment.step(key, state, action, params)](https://github.com/RobertTLange/gymnax/blob/031fcdc2d4eec0601318973014e7660b3ad739de/gymnax/environments/environment.py)
- Use in training: Make physical constants a params pytree and batch them together with the env axis

```
step_params = jax.vmap(env.step, in_axes=(None, 0, 0, 0))
```

### [google/brax](../../analyses/google__brax.md)

- Evidence: [brax/envs/wrappers/training.py · DomainRandomizationVmapWrapper.step (jax.vmap(step, in_axes=[self._in_axes, 0, 0]))](https://github.com/google/brax/blob/e92ec419b7c03679733dd6d4f0a62ce9caa41125/brax/envs/wrappers/training.py)
- Use in training: Carrying sim parameters as a batch dimension like state makes domain randomization nearly free
- Pitfalls: Set in_axes=0 only for fields with a randomization axis and None for the rest to save memory

```
res = jax.vmap(step, in_axes=[self._in_axes, 0, 0])(self._sys_v, state, action)
```

