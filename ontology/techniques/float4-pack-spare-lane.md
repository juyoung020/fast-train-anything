# Store vec3 as float4 with a scalar (min impulse, response) in the spare w lane: one 16-byte vector load (`float4-pack-spare-lane`)

- Category: `memory-layout`
- Bottleneck: `instruction-throughput`, `memory-bandwidth`
- Repositories: 1

Also known as: Store vec3 as float4 and put a scalar (min impulse, response, etc.) in the spare w slot to use one 16-byte vector load

## Cases

### [NVIDIA-Omniverse/PhysX](../../analyses/NVIDIA-Omniverse__PhysX.md)

- Evidence: [physx/source/gpusolver/include/PxgSolverConstraintBlock1D.h · lin0XYZ_minImpulse, lin1XYZ_maxImpulse, ang0XYZ_resp0](https://github.com/NVIDIA-Omniverse/PhysX/blob/f87feb8a733d81fe168e427656bdcc11be104187/physx/source/gpusolver/include/PxgSolverConstraintBlock1D.h)
- Use in training: Store position/velocity vec3 as float4 and use the w slot for a co-used scalar instead of wasting it

```
const float4 _clinVel0_minImpulse = ccon.lin0XYZ_minImpulse[threadIndex];
```

