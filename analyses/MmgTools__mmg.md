# MmgTools/mmg analysis

## Overview
C library for 2D/surface/3D remeshing. Splits, merges, swaps and moves according to a size map (isotropic/anisotropic). commit 8ed2259.

## Speed claims
None.

## Techniques
1. **Unit-box normalization**: `src/common/scalem.c` `MMG5_scale_meshAndSol`: divide by the bounding box's maximum side `delta` to map into [0,1], and undo with `MMG5_unscaleMesh` at the end. This allows the tolerance (`MMG5_EPSD`) to be used as an absolute value.
2. **SCOTCH renumbering**: `src/common/librnbg.c` `MMG5_kPartBoxCompute`: reorder vertices by the result of graph k-partitioning; called twice in `libmmg3d.c`, before and after adaptation (the last time to return a good numbering to the user).
3. **Vertex-pair hash**: `src/common/hash.c`: `key=(KA*a+KB*b)%siz` + chain, building adjacency in linear time.
4. **Point octree**: `src/mmg3d/PRoctree_3d.c`: check nearby points before inserting a new point.
5. **Stage timer**: `chrono(ON/OFF)`.

## Use in training
Renumbering of entity and contact data (locality), hash-based pair deduplication, observation normalization.

## Verification
CTest regression + 3 CI workflows.

## Sources
- https://github.com/MmgTools/mmg/blob/8ed2259164fa4c90be6301d247ecb1db7bd61228/src/common/scalem.c
- https://github.com/MmgTools/mmg/blob/8ed2259164fa4c90be6301d247ecb1db7bd61228/src/common/librnbg.c
- https://github.com/MmgTools/mmg/blob/8ed2259164fa4c90be6301d247ecb1db7bd61228/src/common/hash.c
- https://github.com/MmgTools/mmg/blob/8ed2259164fa4c90be6301d247ecb1db7bd61228/src/mmg3d/PRoctree_3d.c
- https://github.com/MmgTools/mmg/blob/8ed2259164fa4c90be6301d247ecb1db7bd61228/src/mmg3d/libmmg3d.c
