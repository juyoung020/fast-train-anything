# Save compiled executables per input signature with serialize_executable; the next process deserializes in a background thread and calls directly (`serialized-executable-cache`)

- Category: `jit-compilation`
- Bottleneck: `developer-time`, `recompilation`
- Repositories: 1

Also known as: Save compiled executables per input signature with serialize_executable; the next process deserializes them on a background thread and calls them directly

## Cases

### [AI-Hypercomputer/maxdiffusion](../../analyses/AI-Hypercomputer__maxdiffusion.md)

- Evidence: [src/maxdiffusion/aot_cache.py · cached_jit, save_pending, deserialize_and_load](https://github.com/AI-Hypercomputer/maxdiffusion/blob/b77ecf7db673a09846ea05dbfe033bfb412e6f64/src/maxdiffusion/aot_cache.py)
- Use in training: Removes seconds to tens of seconds of compilation when restarting or launching eval processes (even the persistent cache pays tracing+lowering every time)
- Pitfalls: execution_devices must be passed in mesh topology order (default jax.devices() order causes a C++ abort)
- Pitfalls: Deserialized Compiled does not auto-reshard inputs

```
A JAX persistent-compilation-cache hit still pays trace + lowering +
cache-key hashing on every process start (~seconds per big executable).
```

