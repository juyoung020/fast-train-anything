# Stream (__builtin_nontemporal_store) + FlushStream (sfence) to avoid cache pollution by write-once outputs (`cache-hint-loads`)

- Category: `memory-layout`
- Bottleneck: `cache-miss`, `correctness-risk`, `memory-bandwidth`
- Repositories: 4

Also known as: Random codebook lookups with ld.cg (L1 bypass, L2 cache) - so non-reused streaming does not pollute L1 (more than 2x per the comment) / Read and write body velocities updated by other blocks with __ldcg/__stcg (L1 bypass, L2 cache) / Stream (__builtin_nontemporal_store) + FlushStream (sfence) prevent cache pollution by outputs that will not be reread / Use __ldcs/__stcs (streaming) for data not reread and __stcg for L2-only data to avoid cache pollution

## Cases

### [NVIDIA-Omniverse/PhysX](../../analyses/NVIDIA-Omniverse__PhysX.md)

- Evidence: [physx/source/gpucommon/include/PxgIntrinsics.h · Pxldcg, Pxstcg](https://github.com/NVIDIA-Omniverse/PhysX/blob/f87feb8a733d81fe168e427656bdcc11be104187/physx/source/gpucommon/include/PxgIntrinsics.h), [physx/source/gpusolver/src/CUDA/solverMultiBlock.cu · solveBlockPartition](https://github.com/NVIDIA-Omniverse/PhysX/blob/f87feb8a733d81fe168e427656bdcc11be104187/physx/source/gpusolver/src/CUDA/solverMultiBlock.cu)
- Use in training: In iterative solvers, use L2-level loads/stores for cross-block shared state, which also avoids L1 pollution by non-reused streaming data
- Pitfalls: L1 is not coherent across SMs, so reading in L1 a value written by another block in the same kernel risks stale data

```
float4 linVel0 = Pxldcg(iterativeData.solverBodyVelPool[readIndex]);
Pxstcg(&iterativeData.solverBodyVelPool[indexA], make_float4(lv0.x, lv0.y, lv0.z, 0.f));
```

### [Vahe1994/AQLM](../../analyses/Vahe1994__AQLM.md)

- Evidence: [inference_lib/src/aqlm/inference_kernels/cuda_kernel.cu · Code1x16MatVec](https://github.com/Vahe1994/AQLM/blob/e79a896ed6656fe4ed06193d42d004e7d0bbdbb2/inference_lib/src/aqlm/inference_kernels/cuda_kernel.cu)
- Effect: claim: '> 2x'; source: inference_lib/src/aqlm/inference_kernels/cuda_kernel.cu; conditions: Code1x16MatVec comment, hardware not stated
- Use in training: For random lookups into large non-reused tables, bypass L1 to prevent cache pollution

```
// We bypass the L1 cache to avoid massive amounts of memory streaming that doesn't
// actually help us; this brings > 2x speedup.
"ld.cg.global.v4.u32 {%0, %1, %2, %3}, [%4];"
```

### [google/highway](../../analyses/google__highway.md)

- Evidence: [hwy/cache_control.h · Stream / FlushStream](https://github.com/google/highway/blob/0726824ed51f0703729a438b56a4d58a0337be3c/hwy/cache_control.h)
- Use in training: When a large rollout buffer is written once and later read by another core, nontemporal stores leave L2/L3 to hot training data
- Pitfalls: sfence required after nontemporal stores before other threads read

```
__builtin_nontemporal_store(from[i], to + i);
_mm_sfence();
```

### [karpathy/llm.c](../../analyses/karpathy__llm.c.md)

- Evidence: [llmc/cuda_utils.cuh · load128cs / store128cs / store128cg](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/cuda_utils.cuh), [llmc/fused_classifier.cuh · fused_classifier_kernel5 (overwrites dlogits via store128cs)](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/fused_classifier.cuh)
- Use in training: When a kernel reads the same row twice (softmax max/sum then output), make writes streaming so the second read fits in L2.
- Pitfalls: Effect depends on GPU and size. Verify with dev/cuda benchmarks before applying.

```
// reduce cache persistence for the overwritten logits
// to maximise probability that logits remain in cache between prepare_softmax and here
store128cs(logits + idx * P + i * x128::size, packed_logits_vec);
```

