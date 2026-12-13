# Point octree for proximity checks on insertion candidates (`point-octree-neighbor-query`)

- Category: `algo-selection`
- Bottleneck: `algorithmic-complexity`
- Repositories: 1

Also known as: Proximity distance check of insertion candidates with a point octree

## Cases

### [MmgTools/mmg](../../analyses/MmgTools__mmg.md)

- Evidence: [src/mmg3d/PRoctree_3d.c · MMG3D_PROctreein_iso / MMG3D_getListSquare / MMG3D_movePROctree](https://github.com/MmgTools/mmg/blob/8ed2259164fa4c90be6301d247ecb1db7bd61228/src/mmg3d/PRoctree_3d.c)
- Use in training: Use a spatial tree instead of exhaustive O(N²) for entity proximity queries (collision, sensor range)
- Pitfalls: Tree must be updated when points move (MMG3D_movePROctree)

