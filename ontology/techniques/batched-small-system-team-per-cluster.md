# Batch-solve thousands of small local linear systems, one per team (block) (`batched-small-system-team-per-cluster`)

- Category: `kernel-structure`
- Bottleneck: `launch-overhead`, `low-occupancy`
- Repositories: 1

## Cases

### [precice/precice](../../analyses/precice__precice.md)

- Evidence: [src/mapping/BatchedRBFSolver.hpp · BatchedRBFSolver (class comment)](https://github.com/precice/precice/blob/11b447d0bb3d6b29a6b037923dbee42be069bd20/src/mapping/BatchedRBFSolver.hpp), [src/mapping/device/KokkosPUMKernels_Impl.hpp · do_batched_qr — TeamPolicy(nCluster, …), TeamThreadRange](https://github.com/precice/precice/blob/11b447d0bb3d6b29a6b037923dbee42be069bd20/src/mapping/device/KokkosPUMKernels_Impl.hpp)
- Use in training: Batch small per-environment linear systems (contact, IK, MPC subproblems) as one per block with the workspace in shared memory
- Pitfalls: Load balancing where one team takes a whole matrix may not be best (code comment), pivoted Serial QR unsupported

```
// We launch one team per local system
ScratchView work(team.team_scratch(0), 2 * verticesPerCluster);
auto scratchSize = ScratchView::shmem_size(2 * maxClusterSize);
```

