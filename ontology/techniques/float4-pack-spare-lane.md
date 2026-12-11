# vec3 를 float4 로 저장하고 남는 w 칸에 스칼라(최소 충격량·응답 등)를 넣어 16바이트 벡터 로드 1번으로 (`float4-pack-spare-lane`)

- 분류: `memory-layout`
- 병목: `instruction-throughput`, `memory-bandwidth`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA-Omniverse/PhysX](../../analyses/NVIDIA-Omniverse__PhysX.md)

- 근거: [physx/source/gpusolver/include/PxgSolverConstraintBlock1D.h · lin0XYZ_minImpulse, lin1XYZ_maxImpulse, ang0XYZ_resp0](https://github.com/NVIDIA-Omniverse/PhysX/blob/f87feb8a733d81fe168e427656bdcc11be104187/physx/source/gpusolver/include/PxgSolverConstraintBlock1D.h)
- 학습에 쓰는 법: 위치·속도 vec3 는 float4 로, w 칸은 버리지 말고 같이 쓰는 스칼라로

```
const float4 _clinVel0_minImpulse = ccon.lin0XYZ_minImpulse[threadIndex];
```

