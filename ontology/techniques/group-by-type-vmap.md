# Group bodies and actuators by (joint type, tree level) and vmap per group, turning sequential tree traversal into homogeneous batches (`group-by-type-vmap`)

- Category: `vectorization`
- Bottleneck: `branch-divergence`, `python-overhead`
- Repositories: 1

Also known as: Group bodies/actuators by (joint type, tree level) key and vmap per group, turning sequential tree traversal into homogeneous batches

## Cases

### [google-deepmind/mujoco](../../analyses/google-deepmind__mujoco.md)

- Evidence: [mjx/mujoco/mjx/_src/scan.py · flat](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/mjx/mujoco/mjx/_src/scan.py), [mjx/mujoco/mjx/_src/scan.py · body_tree](https://github.com/google-deepmind/mujoco/blob/c06da65a374a8cc6b849f06b3fca685d23d50ee2/mjx/mujoco/mjx/_src/scan.py)
- Use in training: Group heterogeneous entities (joint types, shape types) by kind for branch-free batched ops
- Pitfalls: Compute grows with group count and the XLA graph grows (compile time)

```
key = key_fn(typ_ids); key_typ_ids.setdefault(key, {})...
for _, typ_ids in sorted(key_typ_ids.items()):
    y = _nvmap(f, *[_take(arg, typ_ids[typ]) ...])
```

