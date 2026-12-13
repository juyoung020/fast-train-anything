# Batch-intersect all lidar beams of an env at once; the first requesting sensor casts, others read results (`batched-raycast-shared-cast`)

- Category: `contact-collision`
- Bottleneck: `algorithmic-complexity`, `python-overhead`
- Repositories: 1

Also known as: Batch-intersect all lidar beams in the env at once; the first requesting sensor casts and the rest just read results

## Cases

### [hanruihua/ir-sim](../../analyses/hanruihua__ir-sim.md)

- Evidence: [irsim/lib/algorithm/ray_cast2d_batch.py · RayCast2DBatch, scan, cast_kernel](https://github.com/hanruihua/ir-sim/blob/788a604c83220773866e08b8b7b65b89a93574b4/irsim/lib/algorithm/ray_cast2d_batch.py)
- Use in training: In multi-agent RL, batch all beams once per step instead of computing sensors per agent.
- Pitfalls: static object segments are cached; if an object is moved by hand (geometry_changed) only that sensor casts alone
- Pitfalls: candidate pairs generated in bounded chunks to avoid full sensor x segment matrix memory

```
# The first lidar to ask after the environment rebuilds its geometry tree ...
# triggers one cast of all lidars of the environment; the others read their scans from that cast.
# Sensors with the same beam count are cast together.
```

