# Emerge-Lab/gpudrive — Madrona-based multi-agent driving simulator

## Overview
Runs Waymo Open Motion scenarios in batches on the GPU via the Madrona ECS. torch/JAX/PufferLib wrappers.

## Speed claims
README and paper title "1 million FPS": the conditions are not in the repository.

## Techniques
1. **Lidar warp distribution** (`sim.cpp::lidarSystem`): in GPU mode `idx = threadIdx.x % 32`, one ray per lane traced through the BVH; the CPU uses a sequential loop (#ifdef).
2. **Fixed-K max-heap observation** (`knn.hpp::selectKNearestRoadEntities`): heap of the first K → replace only if closer than the top → O(N log K), no sorting; if there are too few, radius filter then 0 padding. Verified with a full sort only in CPU builds.
3. **Relative-coordinate observation**: rotation and translation relative to the agent.
4. **Closed-form dynamics** (`dynamics.hpp`): kinematic bicycle model (`beta = atan(0.5 tanδ)`), delta model.
5. **World-sorted nodes**: `SortArchetypeNode<…, WorldID>` after reset.

## Use in training
Variable-count surrounding objects → fixed-K heap observation (observation preprocessing inside the simulation kernel). Samples of an agent's internal sensors go to warp lanes.

## Sources
- https://github.com/Emerge-Lab/gpudrive/blob/aa48a431ed127a37610cc2176db30ec73d0c55df/src/sim.cpp
- https://github.com/Emerge-Lab/gpudrive/blob/aa48a431ed127a37610cc2176db30ec73d0c55df/src/knn.hpp
- https://github.com/Emerge-Lab/gpudrive/blob/aa48a431ed127a37610cc2176db30ec73d0c55df/src/dynamics.hpp
