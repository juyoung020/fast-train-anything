# NVIDIA/DALI 분석

커밋 f0763b404c0dcc223d2e4c23c298ee9b489251f0

## 개요
데이터 로딩·전처리를 GPU 로 옮기는 연산자 그래프 라이브러리. 핵심 목표: CPU 전처리 병목(디코딩·증강)과 GPU 유휴 제거.

## 기법 (전처리 줄이기·GPU 꽉 채우기 관점)
1. **GPU 전처리 (gpu-offload-preprocessing)**: 혼합 디코더(호스트 허프만 + GPU), 리사이즈 커널은 선형 보간을 `__fmaf_rn(b-a, q, a)` 하나로, 입력은 `__ldg`(읽기 전용 캐시), 채널 수는 템플릿 상수일 때 언롤.
2. **융합 전처리 커널 (fused-preprocess-kernel)**: slice+flip+normalize+permute+pad 한 커널.
3. **프리페치 큐 (async-prefetch-overlap)**: 기본 깊이 2.
4. **버퍼 재사용 (grow-only-buffer-reuse)**: 핀·GPU 할당/해제는 장치 동기화를 일으키므로 늘리기만. 호스트는 축소 임계값 0.9.
5. **스트림 인지 메모리 풀 (stream-aware-memory-pool)**: VMM 기반, 사전 할당 API. 풀 끄면 "dramatic drop".
6. **스레드 고정 (thread-affinity-pinning)**: DALI_AFFINITY_MASK, 남는 스레드는 GPU 가까운 CPU.
7. **버퍼 사전 크기 (per-op-buffer-presizing)**, **스트림 자동 배정 (auto-stream-assignment)**, **GDS/O_DIRECT 조각 (direct-io-gds-chunking)**.

## 학습에 쓰는 법
픽셀 관측 RL·비전 학습: 디코딩·리사이즈·정규화를 GPU 한 커널로, 버퍼·풀 미리 할당, 로더 스레드 고정, 프리페치 2~4.

## 반면교사
메모리 풀 끄기, VMM 끄기(cudaFree 비관적 동기화).

## 출처
- https://github.com/NVIDIA/DALI/blob/f0763b404c0dcc223d2e4c23c298ee9b489251f0/docs/advanced_topics_performance_tuning.rst
- https://github.com/NVIDIA/DALI/blob/f0763b404c0dcc223d2e4c23c298ee9b489251f0/dali/kernels/imgproc/resample/bilinear_impl.cuh
- https://github.com/NVIDIA/DALI/blob/f0763b404c0dcc223d2e4c23c298ee9b489251f0/dali/pipeline/executor/executor2/stream_assignment.h
