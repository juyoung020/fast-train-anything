# Compile in <root>/tmp/<uuid>, publish atomically via directory rename after fsync + .committed marker (`atomic-publish-cache`)

- Category: `jit-compilation`
- Bottleneck: `correctness-risk`, `developer-time`, `preprocessing-cost`, `recompilation`
- Repositories: 2

Also known as: Compile in <root>/tmp/<uuid>, publish atomically via fsync + directory rename + .committed marker — multiple nodes/users safely share one cache directory / Publish model download cache via staging then a single os.replace (.complete marker), with file locking

## Cases

### [deepseek-ai/DeepJIT](../../analyses/deepseek-ai__DeepJIT.md)

- Evidence: [include/deep_jit/cache/disk.hpp · commit (fsync_dir, std::filesystem::rename)](https://github.com/deepseek-ai/DeepJIT/blob/c1d103f455beace5b3d79f94581acbd88877f1e7/include/deep_jit/cache/disk.hpp)
- Use in training: Eliminate the waste of every rank compiling the same kernel at multi-node training start via a shared cache.
- Pitfalls: If rename gives file_exists someone else published first — check .committed and use as is.

### [google-deepmind/mujoco_menagerie](../../analyses/google-deepmind__mujoco_menagerie.md)

- Evidence: [python/src/mujoco_menagerie/_cache.py · module header](https://github.com/google-deepmind/mujoco_menagerie/blob/526cc497b73413ecd990200b926be9357c6e6b26/python/src/mujoco_menagerie/_cache.py)
- Use in training: When multiple training workers download the same assets, atomic publish + locking prevents duplicate downloads and half-written files.
- Pitfalls: atomic replace requires the same filesystem

```
# A model is published or absent: models/<name>-<oid16>/.complete is the only
# existence test, and publishing is one os.replace from a staging dir on the
# same filesystem.
```

