# 제약 그래프 탐욕 색칠로 같은 색 제약을 락 없이 병렬 풀이(넘친 것은 직렬) (`graph-coloring-partitions`)

- 분류: `thread-sync-reduction`
- 병목: `correctness-risk`, `load-imbalance`, `lock-contention`, `memory-roundtrip`, `wallclock-eval-cost`
- 사용 저장소: 4개

다른 이름: 간선을 그룹 단위로 색칠해 같은 색 안에서는 원자연산 없이 스레드 병렬 누적, 색칠 효율이 낮으면 간선 루프+점 루프 reducer 전략으로 전환 / 같은 물체를 건드리지 않는 제약끼리 파티션(색)으로 묶어 파티션 안은 원자 연산 없이 병렬, 파티션 사이는 순차 / 격자 파티션을 색칠해 같은 색 파티션끼리만 Threads.@threads 로 동시 조립(쓰기 경쟁 없음) / 제약 그래프 탐욕 색칠로 같은 색 제약을 락 없이 병렬 풀이(넘친 것은 직렬)

## 사례

### [NVIDIA-Omniverse/PhysX](../../analyses/NVIDIA-Omniverse__PhysX.md)

- 근거: [physx/source/gpusolver/src/PxgConstraintPartition.cpp · PxgIncrementalPartition](https://github.com/NVIDIA-Omniverse/PhysX/blob/f87feb8a733d81fe168e427656bdcc11be104187/physx/source/gpusolver/src/PxgConstraintPartition.cpp), [physx/source/gpusolver/src/CUDA/solverMultiBlock.cu · solveBlockPartition](https://github.com/NVIDIA-Omniverse/PhysX/blob/f87feb8a733d81fe168e427656bdcc11be104187/physx/source/gpusolver/src/CUDA/solverMultiBlock.cu)
- 학습에 쓰는 법: 접촉·관절 제약이 물체를 공유할 때 Gauss-Seidel 을 GPU 에서 원자 연산·경합 없이 돌리는 표준 방법
- 함정: 파티션 수가 슬랩(32개)을 넘으면 슬랩 추가, 인기 많은 물체(바닥 등)는 파티션 수를 키움 — 정적 물체는 쓰기 대상이 아님
- 함정: 파티션 사이 순차 → 파티션 수만큼 커널 launch(또는 반복)

```
// 물체마다 32비트 비트맵 = 이 물체를 쓰는 파티션 집합(슬랩당 32 파티션)
slabMask0 = slab->mNodeBitmap[node0Index] | (1 << id);
const PxU32 maskNext = partitionId == partitionMask ? 0 : ~(partitionBit + partitionBit - 1u);
const PxU32 idnext = PxLowestSetBit(bitMaskNext);
```

### [WIAS-PDELib/VoronoiFVM.jl](../../analyses/WIAS-PDELib__VoronoiFVM.jl.md)

- 근거: [src/vfvm_assembly.jl · eval_and_assemble (for color in pcolors(...); Threads.@threads for part in pcolor_partitions(...))](https://github.com/WIAS-PDELib/VoronoiFVM.jl/blob/0e89c506fe5e16a9313599b26735a85ffc9e140e/src/vfvm_assembly.jl)
- 학습에 쓰는 법: GPU/CPU 환경에서 원자연산 없이 산포(scatter) 조립 — 충돌 없는 색 그룹별로 병렬 실행.
- 함정: 엣지는 양 끝 DOF를 갱신하므로 노드 루프와 같은 색칠 불변식을 공유할 수 없다(별도 패스). 셀 단위 파티션은 국소 스텐실 전체를 소유하므로 한 색 안에서 함께 처리.

```
for color in pcolors(system.assembly_data)
    Threads.@threads for part in pcolor_partitions(system.assembly_data, color)
        ...
# edges: an edge updates both endpoint DOFs and therefore cannot share
# the node loop's partition-coloring invariant.
```

### [avianphysics/avian](../../analyses/avianphysics__avian.md)

- 근거: [src/dynamics/solver/constraint_graph.rs · ConstraintGraph / GRAPH_COLOR_COUNT = 24 / COLOR_OVERFLOW_INDEX](https://github.com/avianphysics/avian/blob/85e38751db4028363d02c683a8905da41f4edbaf/src/dynamics/solver/constraint_graph.rs), [src/dynamics/solver/plugin.rs · solve_contacts — par_for_each(&mut color.contact_constraints, 64, …)](https://github.com/avianphysics/avian/blob/85e38751db4028363d02c683a8905da41f4edbaf/src/dynamics/solver/plugin.rs)
- 학습에 쓰는 법: GPU/CPU 접촉 풀이를 원자 연산 대신 색별 배치로 — 같은 색 안에선 물체 중복 없음 보장
- 함정: 한 물체가 매우 많은 물체와 닿으면 색이 모자라 overflow 집합(직렬)로 감
- 함정: 정적 물체 제약은 마지막 4색으로 미뤄 우선순위↑(관통 감소), 키네마틱은 더미 바디를 못 써 색칠 대상(캐시 스톨 방지)

```
// Solve overflow constraints serially. They have lower priority, so they are solved first.
for constraint in constraint_graph.colors[COLOR_OVERFLOW_INDEX].contact_constraints.iter_mut() { … }
// Solve contact constraints in each color in parallel.
crate::utils::par_for_each(&mut color.contact_constraints, 64, |_i, constraint| { … });
```

### [su2code/SU2](../../analyses/su2code__SU2.md)

- 근거: [Common/include/toolboxes/graph_toolbox.hpp · colorSparsePattern (groupSize, balanceColors, MaxColors=255, MaxMB=128)](https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/Common/include/toolboxes/graph_toolbox.hpp), [SU2_CFD/include/solvers/CFVMFlowSolverBase.inl · HybridParallelInitialization (ReducerStrategy = parallelEff < COLORING_EFF_THRESH)](https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/SU2_CFD/include/solvers/CFVMFlowSolverBase.inl), [SU2_CFD/include/solvers/CFVMFlowSolverBase.inl · SumEdgeFluxes](https://github.com/su2code/SU2/blob/2360b8c70b3f22f1a9180f700acd1a9f03e7ecbf/SU2_CFD/include/solvers/CFVMFlowSolverBase.inl)
- 학습에 쓰는 법: 입자·접촉·메시 기반 환경에서 공유 노드로 흩뿌리는(scatter) 누적을 atomic/락 대신 색칠 병렬 또는 간선 저장 후 점 단위 합산으로 바꿔 경합을 없앤다
- 함정: 색 균형(balanceColors)은 지역성을 나쁘게 해 기본값 false
- 함정: 이산 adjoint에서는 reducer가 비싸 색칠을 선호하고 그룹 크기를 줄여 효율을 확보(GetEdgeColoringRelaxDiscAdj)
- 함정: reducer 쓸 때는 색 루프 오버헤드를 없애려 자연 색칠(색 1개)로 강제

```
/*--- Get the edge coloring. If the expected parallel efficiency becomes too low setup the
 *    reducer strategy. Where one loop is performed over edges followed by a point loop to
 *    sum the fluxes for each cell and set the diagonal of the system matrix. ---*/
ReducerStrategy = parallelEff < COLORING_EFF_THRESH;
if (ReducerStrategy && (coloring.getOuterSize() > 1)) geometry.SetNaturalEdgeColoring();
```

