# Round cache keys (tolerance) down to powers of 10 to avoid cold setups (`cache-key-quantization`)

- Category: `jit-compilation`
- Bottleneck: `recompilation`
- Repositories: 1

Also known as: Round cache key (tolerance) down to a power of 10 to avoid cold setup

## Cases

### [LuoXueling/MechFoundry](../../analyses/LuoXueling__MechFoundry.md)

- Evidence: [src/warp_wrapper/core/jax_amg_solver.py · tolerance * 10.0 ** math.floor(...)](https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/jax_amg_solver.py)
- Use in training: Continuous values in jit/solver cache keys trigger recompilation every call; quantize them into a few levels to keep cache hits.

```
The tightened tolerance is rounded down to a power of ten: jaxamg caches a
solver and its hierarchy per config string, so a tolerance for every solve
would pay a cold setup on each.
```

