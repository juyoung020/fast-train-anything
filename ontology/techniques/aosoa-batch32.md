# 제약 32개를 한 배치 구조체에 [32] 배열로 넣고 128/256바이트 정렬 — 레인 i가 원소 i (`aosoa-batch32`)

- 분류: `memory-layout`
- 병목: `memory-bandwidth`, `uncoalesced-access`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA-Omniverse/PhysX](../../analyses/NVIDIA-Omniverse__PhysX.md)

- 근거: [physx/source/gpusolver/include/PxgSolverConstraintBlock1D.h · PxgBlockSolverConstraint1DHeader](https://github.com/NVIDIA-Omniverse/PhysX/blob/f87feb8a733d81fe168e427656bdcc11be104187/physx/source/gpusolver/include/PxgSolverConstraintBlock1D.h), [physx/source/gpusolver/src/CUDA/solverBlock.cuh · solve1DBlock](https://github.com/NVIDIA-Omniverse/PhysX/blob/f87feb8a733d81fe168e427656bdcc11be104187/physx/source/gpusolver/src/CUDA/solverBlock.cuh)
- 학습에 쓰는 법: 워프=개체 32개 단위 데이터는 AoSoA로 묶어 구조체 접근이면서 coalesced
- 함정: 배치가 다 안 찼으면(mDescStride < 32) 나머지 레인 쉼

```
PX_ALIGN(128, PxReal invMass0D0[32]);
PX_ALIGN(256, float4 lin0XYZ_minImpulse[32]);   // 512바이트, 워프 1회 = 4 트랜잭션
float invMass0 = ref0 * header->invMass0D0[threadIndex];
```

