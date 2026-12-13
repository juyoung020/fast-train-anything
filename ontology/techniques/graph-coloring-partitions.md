# Color edges in groups so same-color threads accumulate in parallel without atomics; fall back to edge-loop + vertex-loop reducer when coloring is inefficient (`graph-coloring-partitions`)

- Category: `thread-sync-reduction`
- Bottleneck: `correctness-risk`, `load-imbalance`, `lock-contention`, `memory-roundtrip`, `wallclock-eval-cost`
- Repositories: 4

Also known as: Color edges in groups so threads accumulate in parallel without atomics within the same color, switching to an edge-loop + point-loop reducer strategy when coloring efficiency is low / Color the grid partitions and assemble concurrently with Threads.@threads only among same-color partitions (no write races) / Greedy constraint-graph coloring so same-color constraints are solved in parallel without locks (overflow solved serially) / Group constraints that touch no common body into partitions (colors) - parallel without atomics within a partition, sequential across partitions

## Cases

### [NVIDIA-Omniverse/PhysX](../../analyses/NVIDIA-Omniverse__PhysX.md)

- Evidence: [physx/source/gpusolver/src/PxgConstraintPartition.cpp · PxgIncrementalPartition](https://github.com/NVIDIA-Omniverse/PhysX/blob/f87feb8a733d81fe168e427656bdcc11be104187/physx/source/gpusolver/src/PxgConstraintPartition.cpp), [physx/source/gpusolver/src/CUDA/solverMultiBlock.cu · solveBlockPartition](https://github.com/NVIDIA-Omniverse/PhysX/blob/f87feb8a733d81fe168e427656bdcc11be104187/physx/source/gpusolver/src/CUDA/solverMultiBlock.cu)
- Use in training: The standard way to run Gauss-Seidel on the GPU without atomics or contention when contact/joint constraints share bodies
- Pitfalls: If the partition count exceeds a slab (32), add slabs; heavily shared bodies (ground etc.) increase the partition count - static bodies are not write targets
- Pitfalls: Sequential across partitions -> as many kernel launches (or iterations) as partitions

```
// per-body 32-bit bitmap = set of partitions using this body (32 partitions per slab)
slabMask0 = slab->mNodeBitmap[node0Index] | (1 << id);
const PxU32 maskNext = partitionId == partitionMask ? 0 : ~(partitionBit + partitionBit - 1u);
const PxU32 idnext = PxLowestSetBit(bitMaskNext);
```

### [WIAS-PDELib/VoronoiFVM.jl](../../analyses/WIAS-PDELib__VoronoiFVM.jl.md)

- Evidence: [src/vfvm_assembly.jl · eval_and_assemble (for color in pcolors(...); Threads.@threads for part in pcolor_partitions(...))](https://github.com/WIAS-PDELib/VoronoiFVM.jl/blob/0e89c506fe5e16a9313599b26735a85ffc9e140e/src/vfvm_assembly.jl)
- Use in training: Scatter assembly without atomics on GPU/CPU environments - run in parallel per conflict-free color group.
- Pitfalls: Edges update the DOFs at both ends, so they cannot share the same coloring invariant as the node loop (separate pass). Cell-level partitions own their whole local stencil, so they are handled together within one color.

```
for color in pcolors(system.assembly_data)
    Threads.@threads for part in pcolor_partitions(system.assembly_data, color)
        ...
# edges: an edge updates both endpoint DOFs and therefore cannot share
# the node loop's partition-coloring invariant.
```

### [avianphysics/avian](../../analyses/avianphysics__avian.md)

- Evidence: [src/dynamics/solver/constraint_graph.rs · ConstraintGraph / GRAPH_COLOR_COUNT = 24 / COLOR_OVERFLOW_INDEX](https://github.com/avianphysics/avian/blob/85e38751db4028363d02c683a8905da41f4edbaf/src/dynamics/solver/constraint_graph.rs), [src/dynamics/solver/plugin.rs · solve_contacts — par_for_each(&mut color.contact_constraints, 64, …)](https://github.com/avianphysics/avian/blob/85e38751db4028363d02c683a8905da41f4edbaf/src/dynamics/solver/plugin.rs)
- Use in training: Solve GPU/CPU contacts in per-color batches instead of atomics; within a color no body appears twice
- Pitfalls: If one body touches very many bodies, colors run out and it goes to the overflow set (serial)
- Pitfalls: Static-body constraints deferred to the last 4 colors for higher priority (less penetration); kinematic bodies cannot use dummy bodies so they are colored (avoids cache stalls)

```
// Solve overflow constraints serially. They have lower priority, so they are solved first.
for constraint in constraint_graph.colors[COLOR_OVERFLOW_INDEX].contact_constraints.iter_mut() { … }
// Solve contact constraints in each color in parallel.
crate::utils::par_for_each(&mut color.contact_constraints, 64, |_i, constraint| { … });
```

### [su2code/SU2](../../analyses/su2code__SU2.md)

- Evidence: [Common/include/toolboxes/graph_toolbox.hpp · colorSparsePattern (groupSize, balanceColors, MaxColors=255, MaxMB=128)](https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/Common/include/toolboxes/graph_toolbox.hpp), [SU2_CFD/include/solvers/CFVMFlowSolverBase.inl · HybridParallelInitialization (ReducerStrategy = parallelEff < COLORING_EFF_THRESH)](https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/SU2_CFD/include/solvers/CFVMFlowSolverBase.inl), [SU2_CFD/include/solvers/CFVMFlowSolverBase.inl · SumEdgeFluxes](https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/SU2_CFD/include/solvers/CFVMFlowSolverBase.inl)
- Use in training: In particle, contact and mesh-based environments, replace scatter accumulation into shared nodes with colored parallelism or store-edges-then-sum-per-point instead of atomics/locks to remove contention
- Pitfalls: Color balancing (balanceColors) worsens locality so it defaults to false
- Pitfalls: In the discrete adjoint the reducer is expensive so coloring is preferred and group size is reduced to secure efficiency (GetEdgeColoringRelaxDiscAdj)
- Pitfalls: When using the reducer, natural coloring (1 color) is forced to remove color-loop overhead

```
/*--- Get the edge coloring. If the expected parallel efficiency becomes too low setup the
 *    reducer strategy. Where one loop is performed over edges followed by a point loop to
 *    sum the fluxes for each cell and set the diagonal of the system matrix. ---*/
ReducerStrategy = parallelEff < COLORING_EFF_THRESH;
if (ReducerStrategy && (coloring.getOuterSize() > 1)) geometry.SetNaturalEdgeColoring();
```

