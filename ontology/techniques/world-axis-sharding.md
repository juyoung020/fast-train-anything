# Shard the entity axis across GPUs (`world-axis-sharding`)

- Category: `multi-device`
- Bottleneck: `low-occupancy`, `memory-capacity`
- Repositories: 2

Also known as: Distribute case input arrays over a 1D device mesh with NamedSharding / NamedSharding over the world axis, model params replicated

## Cases

### [ImperialCollegeLondon/FENIAX](../../analyses/ImperialCollegeLondon__FENIAX.md)

- Evidence: [feniax/systems/intrinsicShard.py · IntrinsicShardSystem.solve (Mesh(create_device_mesh((jax.device_count(),)), ('x')), device_put(..., NamedSharding(mesh, P('x'))))](https://github.com/ImperialCollegeLondon/FENIAX/blob/710b94981eb4e0101a35a6953b5c243219f16be4/feniax/systems/intrinsicShard.py), [feniax/feniax_shardmain.py · main(device_count) → XLA_FLAGS=--xla_force_host_platform_device_count](https://github.com/ImperialCollegeLondon/FENIAX/blob/710b94981eb4e0101a35a6953b5c243219f16be4/feniax/feniax_shardmain.py)
- Use in training: Split the env batch axis across multiple GPUs (or CPU cores) and run in parallel with no communication.
- Pitfalls: on CPU, fake devices via xla_force_host_platform_device_count give core parallelism — must be set before importing jax

```
self.mesh = Mesh(devices=mesh_utils.create_device_mesh((jax.device_count(),)), axis_names=('x'))
xshard = jax.device_put(self.xpoints, NamedSharding(self.mesh, P('x')))
```

### [learnsyslab/crazyflow](../../analyses/learnsyslab__crazyflow.md)

- Evidence: [crazyflow/sim/sharding.py · world_mesh / placement (PartitionSpec(WORLD_AXIS) vs PartitionSpec())](https://github.com/learnsyslab/crazyflow/blob/e9d5f32243830e0c4d779fca11ee0e3051765486/crazyflow/sim/sharding.py)
- Use in training: Split independent worlds across devices with no communication.

