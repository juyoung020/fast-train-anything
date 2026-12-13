# Tensorize static obstacle geometry once, keep it device-resident, run per-step collision checks on device (`device-resident-static-geometry`)

- Category: `memory-layout`
- Bottleneck: `host-sync`, `pcie-transfer`
- Repositories: 1

Also known as: Tensorize static-obstacle geometry once and keep it resident on the device, doing collision checks on the device every step

## Cases

### [spencerfolk/rotorpy](../../analyses/spencerfolk__rotorpy.md)

- Evidence: [rotorpy/simulate.py · world_collision_tensors / simulate_batch](https://github.com/spencerfolk/rotorpy/blob/40b09697a6a1596d404a67f459941d46a39eedd3/rotorpy/simulate.py)
- Use in training: Make immutable data such as obstacles and maps into GPU tensors at reset/initialization and only read them in the step loop
- Pitfalls: The done judgment in the same loop still comes down to numpy, leaving synchronization

```
# Precompute the collision geometry on the vehicle's device so the per-step
# check never round-trips the state to numpy.
collision_tensors = world_collision_tensors(world, initial_states['x'].device, initial_states['x'].dtype)
```

