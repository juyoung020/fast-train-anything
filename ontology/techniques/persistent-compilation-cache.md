# Disk-persistent compile cache (+ per-XLA-fusion autotune cache) (`persistent-compilation-cache`)

- Category: `jit-compilation`
- Bottleneck: `developer-time`, `recompilation`
- Repositories: 1

Also known as: Persistent on-disk compilation cache (+ per-XLA-fusion autotune cache)

## Cases

### [jax-ml/jax](../../analyses/jax-ml__jax.md)

- Evidence: [jax/_src/compilation_cache.py · get_file_cache, put (zstd/zlib compression)](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/jax/_src/compilation_cache.py), [jax/_src/cache_key.py · get (sha256 of module·platform·XLA flags·compile options·device config)](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/jax/_src/cache_key.py), [docs/persistent_compilation_cache.md · jax_compilation_cache_dir, jax_persistent_cache_min_compile_time_secs, xla_gpu_per_fusion_autotune_cache_dir](https://github.com/jax-ml/jax/blob/a4f9a06f6efa7a90dbd88c4042f2dc60c02f17b0/docs/persistent_compilation_cache.md)
- Use in training: Skip tens of seconds to minutes of compilation per training restart/sweep via the disk cache.
- Pitfalls: The cache is a trust boundary — sharing a directory others can write equals arbitrary code execution
- Pitfalls: XLA flags and device config are in the key, so changing them misses

```
jax.config.update("jax_compilation_cache_dir", "/tmp/jax_cache")
jax.config.update("jax_persistent_cache_min_entry_size_bytes", -1)
jax.config.update("jax_persistent_cache_min_compile_time_secs", 0)
jax.config.update("jax_persistent_cache_enable_xla_caches", "xla_gpu_per_fusion_autotune_cache_dir")
```

