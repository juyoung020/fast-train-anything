# AoSoA: 32 constraints per batch struct as [32] arrays, 128/256-byte aligned; lane i owns element i (`aosoa-batch32`)

- Category: `memory-layout`
- Bottleneck: `memory-bandwidth`, `uncoalesced-access`
- Repositories: 1

Also known as: Put 32 constraints into one batch struct as [32] arrays aligned to 128/256 bytes - lane i handles element i

## Cases

### [NVIDIA-Omniverse/PhysX](../../analyses/NVIDIA-Omniverse__PhysX.md)

- Evidence: [physx/source/gpusolver/include/PxgSolverConstraintBlock1D.h · PxgBlockSolverConstraint1DHeader](https://github.com/NVIDIA-Omniverse/PhysX/blob/f87feb8a733d81fe168e427656bdcc11be104187/physx/source/gpusolver/include/PxgSolverConstraintBlock1D.h), [physx/source/gpusolver/src/CUDA/solverBlock.cuh · solve1DBlock](https://github.com/NVIDIA-Omniverse/PhysX/blob/f87feb8a733d81fe168e427656bdcc11be104187/physx/source/gpusolver/src/CUDA/solverBlock.cuh)
- Use in training: Pack per-warp (32 entities) data as AoSoA to get struct access that is still coalesced
- Pitfalls: If the batch is not full (mDescStride < 32), the remaining lanes idle

```
PX_ALIGN(128, PxReal invMass0D0[32]);
PX_ALIGN(256, float4 lin0XYZ_minImpulse[32]);   // 512 bytes, one warp = 4 transactions
float invMass0 = ref0 * header->invMass0D0[threadIndex];
```

