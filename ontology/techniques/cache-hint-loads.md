# 무작위 코드북 조회는 ld.cg(L1 우회, L2 캐시)로 — 재사용 없는 스트리밍이 L1 을 오염시키지 않게(주석상 2배 이상) (`cache-hint-loads`)

- 분류: `memory-layout`
- 병목: `cache-miss`, `correctness-risk`, `memory-bandwidth`
- 사용 저장소: 2개 · 씨앗 목록에 없는 새 기법

다른 이름: 다른 블록이 갱신하는 물체 속도는 __ldcg/__stcg(L1 우회, L2 캐시)로 읽고 쓰기 / 무작위 코드북 조회는 ld.cg(L1 우회, L2 캐시)로 — 재사용 없는 스트리밍이 L1 을 오염시키지 않게(주석상 2배 이상)

## 사례

### [NVIDIA-Omniverse/PhysX](../../analyses/NVIDIA-Omniverse__PhysX.md)

- 근거: [physx/source/gpucommon/include/PxgIntrinsics.h · Pxldcg, Pxstcg](https://github.com/NVIDIA-Omniverse/PhysX/blob/f87feb8a733d81fe168e427656bdcc11be104187/physx/source/gpucommon/include/PxgIntrinsics.h), [physx/source/gpusolver/src/CUDA/solverMultiBlock.cu · solveBlockPartition](https://github.com/NVIDIA-Omniverse/PhysX/blob/f87feb8a733d81fe168e427656bdcc11be104187/physx/source/gpusolver/src/CUDA/solverMultiBlock.cu)
- 학습에 쓰는 법: 반복 솔버에서 블록 간 공유 상태는 L2 수준 로드·스토어로, 재사용 없는 스트리밍 데이터의 L1 오염도 방지
- 함정: L1은 SM 간 일관성이 없으므로 같은 커널 안에서 다른 블록이 쓴 값을 L1에서 읽으면 낡은 값 위험

```
float4 linVel0 = Pxldcg(iterativeData.solverBodyVelPool[readIndex]);
Pxstcg(&iterativeData.solverBodyVelPool[indexA], make_float4(lv0.x, lv0.y, lv0.z, 0.f));
```

### [Vahe1994/AQLM](../../analyses/Vahe1994__AQLM.md)

- 근거: [inference_lib/src/aqlm/inference_kernels/cuda_kernel.cu · Code1x16MatVec](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/inference_lib/src/aqlm/inference_kernels/cuda_kernel.cu)
- 효과: claim: '> 2x'; source: inference_lib/src/aqlm/inference_kernels/cuda_kernel.cu; conditions: Code1x16MatVec 주석, 하드웨어 미기재
- 학습에 쓰는 법: 재사용 없는 큰 테이블 무작위 조회는 L1 을 우회해 캐시 오염을 막는다

```
// We bypass the L1 cache to avoid massive amounts of memory streaming that doesn't
// actually help us; this brings > 2x speedup.
"ld.cg.global.v4.u32 {%0, %1, %2, %3}, [%4];"
```

