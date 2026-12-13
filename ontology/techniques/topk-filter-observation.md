# After distance computation keep only the K nearest road points via lax.top_k (invalid points set to inf) (`topk-filter-observation`)

- Category: `preprocessing-reduction`
- Bottleneck: `memory-bandwidth`, `preprocessing-cost`
- Repositories: 1

Also known as: After the distance computation, keep only the K nearest road points with lax.top_k (invalid points are inf)

## Cases

### [waymo-research/waymax](../../analyses/waymo-research__waymax.md)

- Evidence: [waymax/datatypes/roadgraph.py · filter_topk_roadgraph_points](https://github.com/waymo-research/waymax/blob/a64dfec9be8576b60d9cecc94f406d9812d4a7d0/waymax/datatypes/roadgraph.py)
- Use in training: Shrink the observation to a fixed K to reduce policy-network input and memory
- Pitfalls: Full distance computation is still O(N) - a spatial index is needed for very large maps

```
valid_distances = jnp.where(roadgraph.valid, distances, float('inf'))
_, top_idx = jax.lax.top_k(-valid_distances, topk)
```

