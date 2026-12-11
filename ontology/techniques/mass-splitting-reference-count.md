# 물체가 활성 슬랩 몇 개에 참여하는지 비트맵 popc 로 세어 질량을 나눠(Jacobi식 평균) 병렬 갱신 (`mass-splitting-reference-count`)

- 분류: `problem-structure`
- 병목: `correctness-risk`, `iteration-count`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA-Omniverse/PhysX](../../analyses/NVIDIA-Omniverse__PhysX.md)

- 근거: [physx/source/gpusolver/src/CUDA/solverBlock.cuh · countActiveSlabs](https://github.com/NVIDIA-Omniverse/PhysX/blob/f87feb8a733d81fe168e427656bdcc11be104187/physx/source/gpusolver/src/CUDA/solverBlock.cuh), [physx/source/gpusolver/src/CUDA/solverMultiBlock.cu · markActiveSlab_rigidBodyPGS](https://github.com/NVIDIA-Omniverse/PhysX/blob/f87feb8a733d81fe168e427656bdcc11be104187/physx/source/gpusolver/src/CUDA/solverMultiBlock.cu)
- 학습에 쓰는 법: 같은 물체를 여러 스레드가 동시에 풀 때 충격량을 참여 수로 나눠 발산 방지
- 함정: 순수 Gauss-Seidel 보다 수렴이 느릴 수 있음(추정)

```
referenceCount += static_cast<PxU32>(__popc(id));
float invMass0 = ref0 * header->invMass0D0[threadIndex];
```

