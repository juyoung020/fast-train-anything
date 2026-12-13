# Farama-Foundation/Gymnasium

## Overview
Standard RL environment API. Vector environments (Sync/Async), auto-reset modes, functional JAX environments, framework conversion wrappers. relevance: core (the interface every training loop touches).

## Speed claims
None.

## Techniques
1. **Shared-memory AsyncVectorEnv**: `vector/async_vector_env.py`, `vector/utils/shared_memory.py`. `copy=False` pitfall.
2. **Auto-reset mode contract** (autoreset-mode-contract, new): `vector/vector_env.py` `AutoresetMode`: NEXT_STEP default, SAME_STEP, DISABLED.
3. **Functional JAX + vmap**: `envs/functional_jax_env.py` `func_env.transform(jax.vmap)`.
4. **Array conversion wrapper** (zero-copy-framework-interop): `wrappers/vector/jax_to_torch.py`.

## Anti-patterns
```python
if jnp.any(self.prev_done):            # branch outside jit → host sync
    to_reset = jnp.where(self.prev_done)[0]   # variable shape
    new_initials = self.func_env.initial(rng)
    next_state = self.state.at[to_reset].set(new_initials)
```
`FunctionalJaxVectorEnv.step`. For GPU-resident training, do a `jnp.where(done, init, state)` masked reset inside jit.

## Sources
- https://github.com/Farama-Foundation/Gymnasium/blob/87e6a07ddda432501f58c50c830cd0c6bb68f19b/gymnasium/vector/async_vector_env.py
- https://github.com/Farama-Foundation/Gymnasium/blob/87e6a07ddda432501f58c50c830cd0c6bb68f19b/gymnasium/vector/vector_env.py
- https://github.com/Farama-Foundation/Gymnasium/blob/87e6a07ddda432501f58c50c830cd0c6bb68f19b/gymnasium/envs/functional_jax_env.py
- https://github.com/Farama-Foundation/Gymnasium/blob/87e6a07ddda432501f58c50c830cd0c6bb68f19b/gymnasium/wrappers/vector/jax_to_torch.py
