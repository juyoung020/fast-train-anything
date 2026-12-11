# 장치 메모리는 CUDA VMM 위 스트림 인지 풀, 핀 메모리는 cudaMallocHost 위 풀, 사전 할당 API (`stream-aware-memory-pool`)

- 분류: `memory-layout`
- 병목: `gpu-idle`, `host-sync`, `memory-capacity`
- 사용 저장소: 2개

다른 이름: cudaMallocAsync/cudaFreeAsync 와 메모리 풀(ReleaseThreshold) 로 할당을 스트림 순서에 넣어 장치 전체 동기·OS 할당 비용 제거 / 장치 메모리는 CUDA VMM 위 스트림 인지 풀, 핀 메모리는 cudaMallocHost 위 풀, 사전 할당 API

## 사례

### [NVIDIA/DALI](../../analyses/NVIDIA__DALI.md)

- 근거: [docs/advanced_topics_performance_tuning.rst · Allocator Configuration / Memory Pool Preallocation](https://github.com/NVIDIA/DALI/blob/f0763b404c0dcc223d2e4c23c298ee9b489251f0/docs/advanced_topics_performance_tuning.rst), [dali/core/mm/async_pool_test.cu · async pool](https://github.com/NVIDIA/DALI/blob/f0763b404c0dcc223d2e4c23c298ee9b489251f0/dali/core/mm/async_pool_test.cu)
- 학습에 쓰는 법: 학습 시작 시 메모리 풀을 미리 할당해 초반 처리량 하락을 없앤다
- 함정: 풀을 끄면 성능이 "극적으로" 떨어진다는 경고, VMM 을 끄면 cudaFree 의 비관적 동기화와 단편화
- 함정: 풀이 커지는 동안 처리량이 일시 하락 → PreallocateDeviceMemory/PreallocatePinnedMemory

### [NVIDIA/cuda-samples](../../analyses/NVIDIA__cuda-samples.md)

- 근거: [cpp/2_Concepts_and_Techniques/streamOrderedAllocation/streamOrderedAllocation.cu · basicStreamOrderAllocation](https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/2_Concepts_and_Techniques/streamOrderedAllocation/streamOrderedAllocation.cu)
- 학습에 쓰는 법: 반복마다 임시 버퍼를 쓰는 커스텀 학습 루프에서 cudaMalloc/cudaFree 동기 제거
- 함정: 풀 해제 임계값을 안 올리면 동기점마다 메모리를 OS 에 돌려줌

```
checkCudaErrors(cudaMallocAsync(&d_a, bytes, stream));
...
checkCudaErrors(cudaFreeAsync(d_a, stream));
```

