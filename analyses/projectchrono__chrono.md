# projectchrono/chrono — a multibody and multiphysics C++ library

## Overview
Vehicles, terrain, FSI, DEM, sensors. CUDA is in `chrono_fsi/sph` (21 .cu), `chrono_dem/gpu` and `chrono_sensor` (OptiX). Read the SPH neighbor-search pipeline.

## Speed claims
No numbers could be confirmed in the repository.

## Techniques (`SphCollisionSystem.cu`)
1. **Active-list compaction**: prefix sum of the active flags → `fillActiveListD`.
2. **Cell-hash sort + shared-memory boundary detection**: `calcHashD` → `thrust::sort_by_key` → `findCellStartEndD` (the previous element's hash is included in block+1 shared memory, and where the hash changes is a cell start/end).
3. **Reordering into sorted order**: `reorderDataD` puts the SoA arrays into sorted order (comment: faster than a thrust sort).
4. **Count → scan → write two-pass neighbor list**: `neighborSearchNum` → `thrust::exclusive_scan` → `neighborSearchID`.

## Anti-patterns
printf diagnostics inside hot kernels (estimated cost).

## Sources
- https://github.com/projectchrono/chrono/blob/795dff3cc702996b03ac7bac1fa8042d1eb2c81f/src/chrono_fsi/sph/physics/SphCollisionSystem.cu
