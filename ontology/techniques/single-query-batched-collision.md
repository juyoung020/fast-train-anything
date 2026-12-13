# One STRtree query + one vectorized intersects instead of a spatial-tree query per body (`single-query-batched-collision`)

- Category: `contact-collision`
- Bottleneck: `python-overhead`
- Repositories: 1

Also known as: Instead of a spatial tree query per object, one STRtree query + one vectorized intersects

## Cases

### [hanruihua/ir-sim](../../analyses/hanruihua__ir-sim.md)

- Evidence: [irsim/env/env_base.py · EnvBase._colliding_objects](https://github.com/hanruihua/ir-sim/blob/788a604c83220773866e08b8b7b65b89a93574b4/irsim/env/env_base.py)
- Use in training: Replace per-object queries inside entity loops with one batch query to remove Python overhead.

```
geoms = np.array([obj._geometry for obj in objects], dtype=object)
obj_idx, other_idx = tree.query(geoms)
keep = (obj_idx != other_idx) & ~unobstructed[other_idx]
```

