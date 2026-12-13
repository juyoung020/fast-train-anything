# Actor threads split trajectories by learner device count and finish device_put_sharded before handoff (zero learner preprocessing) (`shard-to-learner-in-actor`)

- Category: `preprocessing-reduction`
- Bottleneck: `gpu-idle`, `pcie-transfer`, `preprocessing-cost`
- Repositories: 1

Also known as: Actor thread splits trajectories by learner device count and finishes device_put_sharded before handoff (zero learner preprocessing)

## Cases

### [EdanToledo/Stoix](../../analyses/EdanToledo__Stoix.md)

- Evidence: [stoix/systems/ppo/sebulba/ff_ppo.py · prepare_data (jnp.split(jnp.stack(xs), len(learner_devices), axis=1))](https://github.com/EdanToledo/Stoix/blob/8fff19c94a478c1e1ff75fbf10396d488aa25d70/stoix/systems/ppo/sebulba/ff_ppo.py)
- Use in training: Let the collection thread do transfer and batch assembly to learner devices so the learner GPU never idles waiting for data

```
split_data = jax.tree.map(lambda *xs: jnp.split(jnp.stack(xs), len(learner_devices), axis=1), *storage)
```

