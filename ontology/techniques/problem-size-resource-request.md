# Auto-request compute node count as current mesh vertex count / vertices per core (`problem-size-resource-request`)

- Category: `cpu-parallel`
- Bottleneck: `load-imbalance`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Automatically request compute nodes from the current mesh vertex count / vertices per core

## Cases

### [nasa/pyrefine](../../analyses/nasa__pyrefine.md)

- Evidence: [pyrefine/adaptation_driver.py · AdaptationDriver._set_node_request_size](https://github.com/nasa/pyrefine/blob/ce7e404b311c0a85fe68fa0bc2c183906f500492/pyrefine/adaptation_driver.py)
- Use in training: In curricula where problem size grows, size parallel resources (environment count, GPU count) automatically in proportion.

```
cores_request = vertex_count / component.vertices_per_cpu_core
request = int(np.ceil(cores_request / component.pbs.ncpus_per_node))
```

