# Count active slabs per body via bitmap popc and split mass (Jacobi-style averaging) for parallel updates (`mass-splitting-reference-count`)

- Category: `problem-structure`
- Bottleneck: `correctness-risk`, `iteration-count`
- Repositories: 1

Also known as: Count how many active slabs a body participates in with a bitmap popc and divide mass accordingly (Jacobi-style averaging) for parallel updates

## Cases

### [NVIDIA-Omniverse/PhysX](../../analyses/NVIDIA-Omniverse__PhysX.md)

- Evidence: [physx/source/gpusolver/src/CUDA/solverBlock.cuh · countActiveSlabs](https://github.com/NVIDIA-Omniverse/PhysX/blob/f87feb8a733d81fe168e427656bdcc11be104187/physx/source/gpusolver/src/CUDA/solverBlock.cuh), [physx/source/gpusolver/src/CUDA/solverMultiBlock.cu · markActiveSlab_rigidBodyPGS](https://github.com/NVIDIA-Omniverse/PhysX/blob/f87feb8a733d81fe168e427656bdcc11be104187/physx/source/gpusolver/src/CUDA/solverMultiBlock.cu)
- Use in training: When several threads solve the same body simultaneously, divide impulses by the participation count to prevent divergence
- Pitfalls: May converge more slowly than pure Gauss-Seidel (inferred)

```
referenceCount += static_cast<PxU32>(__popc(id));
float invMass0 = ref0 * header->invMass0D0[threadIndex];
```

