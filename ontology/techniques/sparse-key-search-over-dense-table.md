# Sorted key search instead of a dense (2^D+1)^3 lookup table (`sparse-key-search-over-dense-table`)

- Category: `memory-layout`
- Bottleneck: `memory-capacity`
- Repositories: 1

Also known as: Sorted-key search instead of dense (2^D+1)^3 lookup

## Cases

### [LuoXueling/MechFoundry](../../analyses/LuoXueling__MechFoundry.md)

- Evidence: [src/warp_wrapper/core/octree_hierarchy.py · estimated: sparse hierarchical octree (PR #4)](https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/octree_hierarchy.py), [src/warp_wrapper/core/condensation.py · _bsr_find_col](https://github.com/LuoXueling/MechFoundry/blob/5eced5ab9c72b147e44f35c471da7c54415e564e/src/warp_wrapper/core/condensation.py)
- Effect: claim: depth-8 mesh generation 4-5x; source: https://github.com/LuoXueling/MechFoundry/pull/4; conditions: bitwise-identical mesh
- Use in training: For deep grids/octrees, replace dense tables with binary-searchable sorted key arrays to cut memory.

