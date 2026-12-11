# __shfl_xor_sync 워프 축소 → 공유메모리 32칸 → 다시 워프 축소의 2단 블록 축소 (`warp-shuffle-reduction`)

- 분류: `kernel-structure`
- 병목: `host-sync`, `memory-roundtrip`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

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

