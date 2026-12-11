# 무작위 코드북 조회는 ld.cg(L1 우회, L2 캐시)로 — 재사용 없는 스트리밍이 L1 을 오염시키지 않게(주석상 2배 이상) (`cache-hint-loads`)

- 분류: `memory-layout`
- 병목: `cache-miss`, `correctness-risk`, `memory-bandwidth`
- 사용 저장소: 4개

다른 이름: Stream(__builtin_nontemporal_store) + FlushStream(sfence) 로 다시 읽지 않을 출력의 캐시 오염 방지 / 다른 블록이 갱신하는 물체 속도는 __ldcg/__stcg(L1 우회, L2 캐시)로 읽고 쓰기 / 다시 안 읽을 데이터는 __ldcs/__stcs(streaming), L2에만 둘 데이터는 __stcg로 캐시 오염 방지 / 무작위 코드북 조회는 ld.cg(L1 우회, L2 캐시)로 — 재사용 없는 스트리밍이 L1 을 오염시키지 않게(주석상 2배 이상)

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

### [google/highway](../../analyses/google__highway.md)

- 근거: [hwy/cache_control.h · Stream / FlushStream](https://github.com/google/highway/blob/0726824ed51f0703729a438b56a4d58a0337be3c/hwy/cache_control.h)
- 학습에 쓰는 법: 큰 롤아웃 버퍼를 한 번 쓰고 나중에 다른 코어가 읽을 때 비시간 저장으로 L2/L3 를 학습 핫데이터에 양보
- 함정: 비시간 저장 뒤 다른 스레드가 읽기 전 sfence 필수

```
__builtin_nontemporal_store(from[i], to + i);
_mm_sfence();
```

### [karpathy/llm.c](../../analyses/karpathy__llm.c.md)

- 근거: [llmc/cuda_utils.cuh · load128cs / store128cs / store128cg](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/cuda_utils.cuh), [llmc/fused_classifier.cuh · fused_classifier_kernel5 (store128cs 로 dlogits 덮어쓰기)](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/fused_classifier.cuh)
- 학습에 쓰는 법: 한 커널이 같은 행을 두 번 읽는 경우(softmax 최대·합 → 출력) 쓰기는 streaming으로 해서 두 번째 읽기가 L2에 맞게 한다.
- 함정: 효과는 GPU·크기 의존. dev/cuda 벤치로 확인하고 적용.

```
// reduce cache persistence for the overwritten logits
// to maximise probability that logits remain in cache between prepare_softmax and here
store128cs(logits + idx * P + i * x128::size, packed_logits_vec);
```

