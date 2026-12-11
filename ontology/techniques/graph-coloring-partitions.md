# 같은 물체를 건드리지 않는 제약끼리 파티션(색)으로 묶어 파티션 안은 원자 연산 없이 병렬, 파티션 사이는 순차 (`graph-coloring-partitions`)

- 분류: `problem-structure`
- 병목: `correctness-risk`, `memory-roundtrip`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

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

