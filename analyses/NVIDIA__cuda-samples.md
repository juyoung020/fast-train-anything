# NVIDIA/cuda-samples 분석

## 개요
공식 CUDA 예제. 학습 속도와 관련 있는 것만 골랐다(축소, 원자연산, 할당, 그래프, 비동기 복사). 읽은 커밋 `0ec046d`.

## 속도 주장
README 에 정량 주장 없음.

## 기법
1. **reduce6/7** — 그리드 보폭으로 레지스터 선합산 후 워프 셔플, nIsPow2 템플릿으로 경계검사 제거
2. **단일 패스 그리드 축소** — __threadfence + atomicInc 티켓, 마지막 블록만 합산 (두 번째 커널·동기 제거)
3. **워프 집계 원자연산** — coalesced_threads 대표 1개만 atomicAdd, shfl 로 배포
4. **스트림 순서 할당** — cudaMallocAsync/FreeAsync + 풀 임계값
5. **CUDA 그래프**, **memcpy_async 다단 파이프라인**

## 검증
각 예제가 CPU 결과와 비교해 PASSED 출력.

## 출처
- https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/2_Concepts_and_Techniques/reduction/reduction_kernel.cu
- https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/2_Concepts_and_Techniques/threadFenceReduction/threadFenceReduction_kernel.cuh
- https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/3_CUDA_Features/warpAggregatedAtomicsCG/warpAggregatedAtomicsCG.cu
- https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/2_Concepts_and_Techniques/streamOrderedAllocation/streamOrderedAllocation.cu
- https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/3_CUDA_Features/simpleCudaGraphs/simpleCudaGraphs_capture.cu
- https://github.com/NVIDIA/cuda-samples/blob/0ec046d5e99d7214cc8e9fbac2cc1e66f3019878/cpp/3_CUDA_Features/globalToShmemAsyncCopy/globalToShmemAsyncCopy.cu
