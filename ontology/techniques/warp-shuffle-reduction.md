# 그리드 보폭 루프로 스레드당 여러 원소를 레지스터에 먼저 더하고(reduce6) 워프 내부는 __shfl_down_sync 로 (`warp-shuffle-reduction`)

- 분류: `thread-sync-reduction`
- 병목: `host-sync`, `instruction-throughput`, `latency-bound`, `low-occupancy`, `memory-bandwidth`, `memory-roundtrip`, `uncoalesced-access`
- 사용 저장소: 8개

다른 이름: GEMV 축소를 rfactor 로 스레드별 부분합 → 워프 셔플(불가 시 공유메모리 allreduce) / __shfl_xor_sync 워프 축소 → 공유메모리 32칸 → 다시 워프 축소의 2단 블록 축소 / 그리드 보폭 루프로 스레드당 여러 원소를 레지스터에 먼저 더하고(reduce6) 워프 내부는 __shfl_down_sync 로 — 공유메모리·__syncthreads 횟수 감소 / 부하 최댓값 정규화를 워프 하나의 __shfl_xor_sync 버터플라이 리덕션으로 / 워프 리덕션 — 지원 연산은 redux.sync 하드웨어 명령, 아니면 shfl.down 버터플라이 / 워프 셔플(__shfl_down_sync) 축약 + 128비트 벡터 적재로 HBM 대역폭 한계까지 / 행 max/sum 을 4스레드(quad) __shfl_xor 버터플라이로 레지스터 안에서 리덕션 / 행 하나를 블록이 나눠 읽고(병합) smem 트리 축약 → 워프 셔플 축약

## 사례

### [Dao-AILab/flash-attention](../../analyses/Dao-AILab__flash-attention.md)

- 근거: [hopper/softmax.h · quad_allreduce_](https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/hopper/softmax.h)
- 학습에 쓰는 법: 행 단위 통계(정규화, 로그확률)를 공유메모리 없이 셔플로
- 함정: MMA 누산기 레이아웃상 한 행이 4스레드에 걸쳐 있음 — 레이아웃이 바뀌면 리덕션 폭도 바뀜

### [Maharshi-Pandya/cudacodes](../../analyses/Maharshi-Pandya__cudacodes.md)

- 근거: [softmax/kernels/sharedmem_2.cu · smem 축약](https://github.com/Maharshi-Pandya/cudacodes/blob/9a459b1007c68430c801389f4eaf31cf31b906a6/softmax/kernels/sharedmem_2.cu), [softmax/kernels/shfl_3.cu · __shfl_down_sync](https://github.com/Maharshi-Pandya/cudacodes/blob/9a459b1007c68430c801389f4eaf31cf31b906a6/softmax/kernels/shfl_3.cu)
- 효과: claim: 88.1ms → 6.61ms(smem 축약 단계); source: softmax/README.md; conditions: GTX 1050Ti
- 학습에 쓰는 법: 배치×행동 차원 softmax에서 행당 블록 배치
- 함정: 스레드 하나가 행 전체를 맡는 naive는 병합도 병렬도 없음 — 가장 큰 이득은 행을 블록에 나누는 것

### [NVIDIA/cccl](../../analyses/NVIDIA__cccl.md)

- 근거: [cub/cub/warp/specializations/warp_reduce_shfl.cuh · WarpReduceShfl (warp_redux 분기)](https://github.com/NVIDIA/cccl/blob/4733e10ff67bb1aaeba9d76646ec21b5cf2a9946/cub/cub/warp/specializations/warp_reduce_shfl.cuh)
- 학습에 쓰는 법: 정수 카운트(완료 개체 수, 마스크 합)는 redux.sync 한 명령으로
- 함정: redux.sync 는 정수형·일부 연산만(SM80+)

```
if constexpr (is_full_warp && (AllValidLanes || has_identity) && is_warp_redux_op_supported<ReductionOp, T>)
  if (const auto output = _CUB::detail::warp_redux(reduce_value, member_mask, reduction_op)) ...
```

### [NVIDIA/cuda-samples](../../analyses/NVIDIA__cuda-samples.md)

- 근거: [cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu · reduce6 / reduce7](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu)
- 학습에 쓰는 법: 손실·노름·통계 축소 커널의 기본형
- 함정: nIsPow2 같은 템플릿 분기로 경계 검사를 컴파일 시간에 제거해야 빠름

```
while (i < n) {
    mySum += g_idata[i];
    if (nIsPow2 || i + blockSize < n) mySum += g_idata[i + blockSize];
    i += gridSize;
}
...
mySum += __shfl_down_sync(mask, mySum, offset);
```

### [apache/tvm](../../analyses/apache__tvm.md)

- 근거: [python/tvm/s_tir/dlight/gpu/gemv.py · GEMV.apply](https://github.com/apache/tvm/blob/77f5bb6f91353a417178941c3e2569cf8d26f722/python/tvm/s_tir/dlight/gpu/gemv.py)
- 학습에 쓰는 법: 배치 1 추론(행렬-벡터)·가치 헤드 같은 축소는 스레드 부분합 + 워프 셔플

### [deepseek-ai/LPLB](../../analyses/deepseek-ai__LPLB.md)

- 근거: [lplb/resources/csrc-tmpl/minilp.cu · kernel_solve (Scale global_workload to have max value of 1)](https://github.com/deepseek-ai/LPLB/blob/0490f79452f7ef277e814449600b1b1dd4c663b3/lplb/resources/csrc-tmpl/minilp.cu)
- 학습에 쓰는 법: 작은 벡터의 최댓값·합은 블록 리덕션 대신 워프 하나로.

```
for (int offset = 16; offset > 0; offset >>= 1)
  workload_max = fmaxf(workload_max, __shfl_xor_sync(0xffffffff, workload_max, offset));
```

### [karpathy/llm.c](../../analyses/karpathy__llm.c.md)

- 근거: [llmc/cuda_utils.cuh · warpReduceSum / warpReduceMax / blockReduce](https://github.com/karpathy/llm.c/blob/f1e2ace651495b74ae22d45d1723443fd00ecd3a/llmc/cuda_utils.cuh)
- 학습에 쓰는 법: LayerNorm·softmax·노름 계산의 행 축소 기본 부품.
- 함정: 호출마다 정적 공유메모리 128B — 루프 안에서 쓰면 final_sync=true.

```
for (int offset = 16; offset > 0; offset /= 2)
    val += __shfl_xor_sync(0xFFFFFFFF, val, offset);
...
if (lane_id == 0) { shared_val[warp_id] = warp_val; }
__syncthreads();
warp_val = (lane_id < num_warps) ? shared_val[lane_id] : out_of_bounds;
```

### [pranjalssh/fast.cu](../../analyses/pranjalssh__fast.cu.md)

- 근거: [h100/sum.cu · warpReduce2 / sumKernel2](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/sum.cu)
- 효과: claim: 3240 GB/s (cub 3193 GB/s); source: h100/sum.cu; conditions: H100, 2^30 int
- 학습에 쓰는 법: 보상 합·리턴 정규화·로그 확률 합 같은 축약을 공유메모리 왕복 없이 끝낸다
- 함정: atomicAdd 최종 합은 float이면 비결정적

```
for (int offset = WARP_SIZE / 2; offset > 0; offset /= 2)
    sum += __shfl_down_sync(0xFFFFFFFF, sum, offset);
```

