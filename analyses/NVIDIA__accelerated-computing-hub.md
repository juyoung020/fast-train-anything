# NVIDIA/accelerated-computing-hub — NVIDIA 공식 GPU 프로그래밍 교육 자료

## 개요
CUDA C++(Thrust·CUB·libcu++), Accelerated Python, stdpar, nvmath-python, FP64 에뮬레이션, MuJoCo/Newton sim2real 튜토리얼, GTC 발표 자료. 파일 1,065개, 대부분 노트북 + Sources/Solutions.

## 기법
- **compute-io-overlap-async**: GPU 500스텝 비동기 계산 중 호스트가 직전 결과를 저장 → 쓰기 시간을 숨김. 후처리(저장)를 계산 뒤로 숨기는 정석.
- **pinned-host-staging**: `cuda::make_pinned_buffer`, `cuda::stream`, copy-overlap 예제. Best Practices 10.1(pinned, 비기본 스트림, 단계별 복사·실행 겹치기)과 대응.
- **layered-profiling**: NVTX 범위 + nsys.
- **ozaki-int8-fp64-emulation**: FP64 → 행/열 최대값으로 지수 정렬 → INT8 조각(비트 연산) → 조각 쌍 IGEMM(일부 생략) → 반대각선 누적, FP64 변환, 스케일 복원. 비융합 → 부분 융합 → cuBLASDx 완전 융합 연습.
- **cub-block-primitives**: BlockRadixSort로 타일 중앙값.

## 반면교사
pageable 메모리로는 비동기 복사가 안 된다(02.04 장의 동기).

## 학습에 쓰는 법
- 롤아웃 중 체크포인트·비디오·로그 저장은 호스트 스레드에서, GPU는 다음 스텝을 계속.
- 소비자 GPU(FP64 1/64)에서 FP64가 필요한 시뮬 선형대수는 Ozaki 에뮬레이션 후보.

## 출처
- https://github.com/NVIDIA/accelerated-computing-hub/blob/bb3d1dbc6bda28922afe3a4dfe56b75b23df7857/tutorials/cuda-cpp/notebooks/02.04-Pinned-Memory/Solutions/compute-io-overlap.cpp
- https://github.com/NVIDIA/accelerated-computing-hub/blob/bb3d1dbc6bda28922afe3a4dfe56b75b23df7857/resources/blogs/modern_cuda_cpp_blogpost/code_steps/6_span_nvtx_cub_container_pinned_stream.cu
- https://github.com/NVIDIA/accelerated-computing-hub/blob/bb3d1dbc6bda28922afe3a4dfe56b75b23df7857/tutorials/floating-point-emulation/notebooks/03-Ozaki-I-Emulation/03.01-UnfusedEmulation.ipynb
