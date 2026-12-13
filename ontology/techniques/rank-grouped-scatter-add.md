# In a DSL forbidding repeated indices, group same-location entries by rank and assemble with a few set ops (`rank-grouped-scatter-add`)

- Category: `memory-layout`
- Bottleneck: `algorithmic-complexity`, `python-overhead`
- Repositories: 1

Also known as: In a DSL that forbids repeated indices, group same-position entries by rank and assemble with a few set calls

## Cases

### [LSDOlab/aframe](../../analyses/LSDOlab__aframe.md)

- Evidence: [aframe/core/frame.py · _scatter_add](https://github.com/LSDOlab/aframe/blob/630e63e317e5bdc5bb2cc9245f9df68478fe161f/aframe/core/frame.py)
- Use in training: Assembly scheme for differentiable frameworks without atomic scatter-add, bounding graph node count by max multiplicity.
- Pitfalls: Number of set calls equals the max entries overlapping at one position (node connectivity)

```
unique, first, inverse = np.unique(positions[order], return_index=True, return_inverse=True)
rank = np.arange(order.size) - first[inverse]
for r in range(1, rank.max() + 1):
    out = out.set(csdl.slice[at], out[at] + values[order[rank == r].tolist()])
```

