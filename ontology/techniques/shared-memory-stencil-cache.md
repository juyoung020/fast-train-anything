# Reused stencil inputs in shared memory and registers (`shared-memory-stencil-cache`)

- Category: `memory-layout`
- Bottleneck: `memory-bandwidth`, `memory-roundtrip`
- Repositories: 6

Also known as: Block-local storage (BLS) - automatically convert neighbor reads of a struct-for loop to a block shared-memory scratchpad / Copy the iterative-data descriptor (IterativeSolveData) into shared memory at kernel start / In the Pooling, 1D Conv and Matmul puzzles, load the block input into smem once and reuse it / The block's row (threadIdx.y==0) loads evaluation points and normals into shared memory, with vertices kept in global (L1) / Tiling (smem reuse) and privatization (local variable copies) checklist examples / memopt - run one dimension (loopdim) as an in-thread loop and cyclically cache read-only stencil inputs in shared memory and registers

## Cases

### [NVIDIA-Omniverse/PhysX](../../analyses/NVIDIA-Omniverse__PhysX.md)

- Evidence: [physx/source/gpusolver/src/CUDA/solverMultiBlock.cu · solveBlockPartition (__shared__ IterativeSolveData iterativeData)](https://github.com/NVIDIA-Omniverse/PhysX/blob/f87feb8a733d81fe168e427656bdcc11be104187/physx/source/gpusolver/src/CUDA/solverMultiBlock.cu)
- Use in training: Load the pointer bundle all threads read into shared memory once to eliminate repeated global loads

### [gpu-mode/lectures](../../analyses/gpu-mode__lectures.md)

- Evidence: [lecture_008/tiling.cu · tiled matmul](https://github.com/gpu-mode/lectures/blob/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_008/tiling.cu), [lecture_008/privatization.cu · vectorAddPrivatized](https://github.com/gpu-mode/lectures/blob/09a09b68a691f979e1add2d5b0c6955b245bef42/lecture_008/privatization.cu)
- Use in training: Aggregations updating the same global address many times (histograms, replay priorities) use block-private copies then merge
- Pitfalls: privatization example has no reuse so no effect; meaningful when updating the same address many times like histograms (privatization2.cu)

### [omlins/ParallelStencil.jl](../../analyses/omlins__ParallelStencil.jl.md)

- Evidence: [src/memopt.jl · memopt (optvars, loopdim, loopsize, optranges, use_shmemhalos, MAX_AUTO_OPTVARS)](https://github.com/omlins/ParallelStencil.jl/blob/d465585bf8ba687a5125447f28c50368a5627a2f/src/memopt.jl), [src/memopt.jl · loop (loopoffset = (blockIdx().z-1)*loopsize)](https://github.com/omlins/ParallelStencil.jl/blob/d465585bf8ba687a5125447f28c50368a5627a2f/src/memopt.jl)
- Use in training: In stencil updates of a grid environment, keep the z-axis loop inside the thread and roll neighbor values through registers to remove global-memory re-reads.
- Pitfalls: 2-index kernels do not support shared-memory-related keywords (error).
- Pitfalls: Arrays that read only a single point are automatically excluded from caching (remove_single_point_optvars).

```
if optvars == (Symbol(""),)
    optvars = Tuple(A for A in keys(readonlyvars) if ...)
    if length(optvars) > MAX_AUTO_OPTVARS
        # automatically chosen starting from the read-only arrays with the most accesses
```

### [samayala22/tinyvlm](../../analyses/samayala22__tinyvlm.md)

- Evidence: [vlm/backends/cuda/include/vlm_backend_cuda_kernels.cuh · kernel_influence (sharedCollocX/Y/Z, sharedNormalX/Y/Z)](https://github.com/samayala22/tinyvlm/blob/6e731a0b8dc1620a0bd0f97d191a397a28b063fc/vlm/backends/cuda/include/vlm_backend_cuda_kernels.cuh)
- Effect: claim: Putting even the vertices in shared memory worsened the L1 hit rate (comment); source: vlm/backends/cuda/include/vlm_backend_cuda_kernels.cuh; conditions: Author profile, no figures stated
- Use in training: In pair-interaction kernels, put only the heavily reused axis in shared memory, leave the rest to L1 and decide by profile.
- Pitfalls: Putting every input into shared memory is not always a gain - only the heavily reused side
- Pitfalls: if (j >= n || i >= m) return comes before the sync, so in boundary blocks some threads never reach the sync (inferred - undefined-behavior risk)

```
if (threadIdx.y == 0) {
    sharedCollocX[threadIdx.x] = collocs[0*collocs_ld + i]; ...
}
cg::this_thread_block().sync();
// Tried to put them in shared memory but got worse L1 hit rate.
const float3 vertex0{v[0*v_ld + v0], v[1*v_ld + v0], v[2*v_ld + v0]};
```

### [srush/GPU-Puzzles](../../analyses/srush__GPU-Puzzles.md)

- Evidence: [GPU_puzzlers.py · Puzzle 9 Pooling / 11 1D Convolution / 14 Matrix Multiply](https://github.com/srush/GPU-Puzzles/blob/b3c4b237d7f0dc6d82055b753c8ea6e0cbb845eb/GPU_puzzlers.py)
- Use in training: Practice smem reuse for stencil-type sims (grid fluids, fields)

### [taichi-dev/taichi](../../analyses/taichi-dev__taichi.md)

- Evidence: [taichi/transforms/make_block_local.cpp · make_block_local_offload](https://github.com/taichi-dev/taichi/blob/ba0e81dce559fb63a5958bf82feb1d00c55c02fe/taichi/transforms/make_block_local.cpp)
- Use in training: Shared-memory cache with the ti.block_local hint in grid-based sims (MPM P2G/G2P, stencils)
- Pitfalls: Write-access BLS unsupported, and simultaneous read and accumulate unsupported (TI_ASSERT)

