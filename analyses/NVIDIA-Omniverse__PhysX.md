# NVIDIA-Omniverse/PhysX — PhysX SDK GPU 솔버

## 개요
Isaac Sim/Lab·Omniverse가 쓰는 물리 엔진 소스(BSD-3). GPU 부분은 `gpusolver`(23 .cu), `gpunarrowphase`(48), `gpusimulationcontroller`(24), `gpuarticulation`(6), `gpubroadphase`. 강체 PGS/TGS 솔버를 중심으로 읽음.

## 속도 주장
저장소 안에 수치 없음.

## 기법
### 1. 그래프 색칠 파티션 (graph-coloring-partitions)
- 물체를 공유하지 않는 제약끼리 파티션으로 묶음. 파티션 안은 병렬·원자 연산 없음, 파티션 사이 순차(`solveBlockPartition(…, partitionIndex)`).
- CPU 쪽 `PxgIncrementalPartition`이 **증분** 갱신: 물체마다 32비트 비트맵(슬랩당 32 파티션), `PxLowestSetBit`로 다음/이전 파티션을 찾고, 추가·삭제된 쌍만 갱신.
- 엣지 슬랩은 캐시 줄을 넘지 않게 정렬(`allocateSlab`).

### 2. AoSoA 32 배치 (aosoa-batch32)
```cpp
PX_ALIGN(128, PxReal  invMass0D0[32]);
PX_ALIGN(256, float4  lin0XYZ_minImpulse[32]);   // 512 B
```
워프 하나 = 배치 하나, 레인 i가 원소 i → 각 필드 접근이 128B 정렬 연속 접근.

### 3. float4 패킹 (float4-pack-spare-lane)
vec3 + 스칼라를 float4 하나에(`lin0XYZ_minImpulse`, `ang0XYZ_resp0`) → 16B 벡터 로드 1회.

### 4. L1 우회 로드 (cache-hint-loads)
`Pxldcg = __ldcg`, `Pxstcg = __stcg`(L2만). 물체 속도 풀은 다른 블록·다음 파티션이 갱신하므로 L1 낡은 값 위험 회피 + 스트리밍 데이터의 L1 오염 방지. 속도 풀도 32개 단위 블록(`ComputeAverageBodyBatchStartIndex: 2*(i & ~31) + (i & 31)`) — lin/ang를 32 간격으로 교차 저장.

### 5. 질량 분할 참조 수 (mass-splitting-reference-count)
활성 슬랩을 `atomicOr`로 비트 표시 → `__popc`로 세서 `invMass *= ref`. 같은 물체를 여러 슬랩이 동시에 풀 때 평균화.

### 6. 그 밖
- `__launch_bounds__(SOLVE_BLOCK_PARTITION, 8)`, 기수 정렬은 `(RADIX_SORT, 1)`. 주 솔버 커널의 launch_bounds는 주석 처리.
- 커널 시작에 디스크립터 구조체를 공유메모리로 복사.
- 워프 셔플로 vec3 두 개 교환(`__shfl_sync` 6회).

## 학습에 쓰는 법
접촉 많은 GPU 시뮬을 직접 짤 때: (1) 제약 색칠 → 원자 연산 제거, (2) 32개 AoSoA 배치, (3) float4 패킹, (4) 블록 간 공유 상태는 ldcg/stcg.

## 출처
- https://github.com/NVIDIA-Omniverse/PhysX/blob/f87feb8a733d81fe168e427656bdcc11be104187/physx/source/gpusolver/src/CUDA/solverMultiBlock.cu
- https://github.com/NVIDIA-Omniverse/PhysX/blob/f87feb8a733d81fe168e427656bdcc11be104187/physx/source/gpusolver/src/CUDA/solverBlock.cuh
- https://github.com/NVIDIA-Omniverse/PhysX/blob/f87feb8a733d81fe168e427656bdcc11be104187/physx/source/gpusolver/include/PxgSolverConstraintBlock1D.h
- https://github.com/NVIDIA-Omniverse/PhysX/blob/f87feb8a733d81fe168e427656bdcc11be104187/physx/source/gpusolver/src/PxgConstraintPartition.cpp
- https://github.com/NVIDIA-Omniverse/PhysX/blob/f87feb8a733d81fe168e427656bdcc11be104187/physx/source/gpucommon/include/PxgIntrinsics.h
- https://github.com/NVIDIA-Omniverse/PhysX/blob/f87feb8a733d81fe168e427656bdcc11be104187/physx/source/gpucommon/src/CUDA/radixSortImpl.cu
