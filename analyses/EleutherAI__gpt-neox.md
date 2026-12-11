# EleutherAI/gpt-neox — Megatron+DeepSpeed 학습기

## 개요
Pythia·NeoX-20B 학습 코드. 레지스터 수준 요령은 융합 softmax 커널, 전처리 쪽은 C++ 인덱스·mmap 데이터셋. 공개 속도 수치 없음.

## 기법
1. **행 전체 레지스터 softmax** (`megatron/fused_kernels/scaled_upper_triang_masked_softmax.h`): `log2_elements` 템플릿 → `WARP_ITERATIONS = 2^n/32`, 128 이하면 워프당 2행, 반복 4 이상이면 4원소 벡터 적재. `acc_t elements[WARP_BATCH][WARP_ITERATIONS]` 에 행을 올리고 warp_reduce(shfl_xor)로 max·sum, 다시 쓰기 1회. causal 범위 밖은 읽지 않고 -inf.
2. **C++ 인덱스 생성** (`megatron/data/helpers.cpp`): build_sample_idx·blending 인덱스를 pybind로.
3. **mmap 데이터셋 + 페이지 캐시 예열** (`indexed_dataset.py`).
4. DeepSpeed ZeRO + Megatron 3D 병렬.

## 학습에 쓰는 법
작은 고정 길이 축소 연산은 "행을 레지스터에, 길이는 템플릿 상수" 커널. 데이터 인덱스·혼합 계산은 C++ + 캐시.

## 출처
- https://github.com/EleutherAI/gpt-neox/blob/4b7d32bb7f6b96ce3ff6014b83a174a4448043d4/megatron/fused_kernels/scaled_upper_triang_masked_softmax.h
- https://github.com/EleutherAI/gpt-neox/blob/4b7d32bb7f6b96ce3ff6014b83a174a4448043d4/megatron/data/helpers.cpp
- https://github.com/EleutherAI/gpt-neox/blob/4b7d32bb7f6b96ce3ff6014b83a174a4448043d4/megatron/data/indexed_dataset.py
