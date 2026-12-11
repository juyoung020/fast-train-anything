# 워프그룹을 역할별로 나눔 — TMA 적재 워프 + QK GMMA·softmax 워프그룹 + PV GMMA 워프그룹 (`warp-specialized-producer-consumer`)

- 분류: `async-pipelining`
- 병목: `latency-bound`, `tensor-core-underuse`
- 사용 저장소: 1개 · 씨앗 목록에 없는 새 기법

## 사례

### [NVIDIA/TensorRT-LLM](../../analyses/NVIDIA__TensorRT-LLM.md)

- 근거: [cpp/kernels/xqa/mha_sm90.cu · kernel_mha (warpIdx.z == 0 / 1 / 2)](https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/kernels/xqa/mha_sm90.cu)
- 학습에 쓰는 법: sm90 이상에서 메모리 바운드 커널은 적재 전담 워프와 계산 워프를 분리해 TMA 대기와 계산을 겹친다
- 함정: 공유메모리 배리어(생산자-소비자)로 단계를 넘겨야 하며, 레지스터 예산을 역할별로 다르게 써야 occupancy 를 지킨다

```
__launch_bounds__(128 * 3, headElems* ctaNbQHeads <= 128 * 16 ? 3 : 2)
auto const warpIdx = getWarpIdx(uint3{128, 1, 3});
if (warpIdx.z == 0) { ... gmma::mma_async_shmA ... }
else if (warpIdx.z == 1) { ... }
else { assert(warpIdx.z == 2); /* Q/K/V loader warps */ }
```

