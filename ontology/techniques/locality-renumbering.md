# Renumber elements (e.g. Morton order) for memory locality; adopt only if better by a margin (`locality-renumbering`)

- Category: `memory-layout`
- Bottleneck: `cache-miss`, `memory-bandwidth`, `uncoalesced-access`
- Repositories: 3

Also known as: Renumber elements in Morton order etc. for memory locality, adopted only when better than the existing order by at least a margin / Renumber vertices with SCOTCH k-partitioning (cache locality) / Reorder cell numbers by RCM or Morton order, applied only if the mean neighbor index distance drops by at least 10 %

## Cases

### [MmgTools/mmg](../../analyses/MmgTools__mmg.md)

- Evidence: [src/common/librnbg.c · MMG5_kPartBoxCompute](https://github.com/MmgTools/mmg/blob/8ed2259164fa4c90be6301d247ecb1db7bd61228/src/common/librnbg.c), [src/mmg3d/libmmg3d.c · MMG5_scotchCall (twice, before and after adaptation)](https://github.com/MmgTools/mmg/blob/8ed2259164fa4c90be6301d247ecb1db7bd61228/src/mmg3d/libmmg3d.c)
- Use in training: Reorder graph, mesh and particle data so neighbors get nearby indices, making gather accesses contiguous
- Pitfalls: Only with the USE_SCOTCH build option, otherwise only a warning (MMG5_warnScotch)

### [PyFR/PyFR](../../analyses/PyFR__PyFR.md)

- Evidence: [pyfr/partitioners/renumber.py · ElementRenumberer._morton_order](https://github.com/PyFR/PyFR/blob/6c98fd739dbd1e275484343b9a81891952abaa96/pyfr/partitioners/renumber.py)
- Use in training: In multi-agent and grid sims where many entities reference neighbors, sort by spatial order to improve coalescing

```
def __init__(self, codec, grpsz=32, linesz=16, blksz=256, margin=0.05):
    # Fraction by which a new ordering must beat the native ordering
```

### [mberto79/XCALibre.jl](../../analyses/mberto79__XCALibre.jl.md)

- Evidence: [src/Mesh/Mesh_2_reorder.jl · reorder_mesh!(mesh; method=:rcm | :morton)](https://github.com/mberto79/XCALibre.jl/blob/e22f1a32f6fcf8812041c7fd0b5d740a855e6c45/src/Mesh/Mesh_2_reorder.jl)
- Use in training: Sort entity (particle, cell, agent) arrays so spatial neighbors are also close in memory to improve cache and coalesced access.
- Pitfalls: Serial meshes only, call before adapt/distribute. Output fields also follow the new order

```
# The mesh is left unchanged unless the new order shortens the mean index distance
# between neighbouring cells by at least 10%.
```

