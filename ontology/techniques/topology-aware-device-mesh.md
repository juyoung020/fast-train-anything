# Factor model-parallel tiles (x,y,z,core) by physical topology, fill same-node cores first, keep host contiguity (`topology-aware-device-mesh`)

- Category: `multi-device`
- Bottleneck: `communication`, `network-bandwidth`
- Repositories: 1

Also known as: Take model-parallel tiles (x,y,z,core) as physical topology factors and fill same-node cores first, keeping host contiguity

## Cases

### [google-research/t5x](../../analyses/google-research__t5x.md)

- Evidence: [t5x/partitioning.py · get_mesh (model_parallel_submesh, tile_by_host_if_needed)](https://github.com/google-research/t5x/blob/2045b332cf19887885a74ef1bd6b2adb2a7ca634/t5x/partitioning.py)
- Use in training: Keep TP groups within the fastest links (same chip/node)

```
# if you need a tile of more than 1 core, then you should first increase `core`:
# e.g., for TPU v3, (1,1,1,2) is better than (2,1,1,1).
```

