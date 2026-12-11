# 자르기·뒤집기·정규화·채널 전치·패딩을 한 번 읽고 한 번 쓰는 단일 커널로 융합 (`fused-preprocess-kernel`)

- 분류: `kernel-fusion`
- 병목: `memory-roundtrip`, `preprocessing-cost`
- 사용 저장소: 1개

## 사례

### [NVIDIA/DALI](../../analyses/NVIDIA__DALI.md)

- 근거: [dali/kernels/slice/slice_flip_normalize_permute_pad_gpu.h · SliceFlipNormalizePermutePadGpu](https://github.com/NVIDIA/DALI/blob/f0763b404c0dcc223d2e4c23c298ee9b489251f0/dali/kernels/slice/slice_flip_normalize_permute_pad_gpu.h)
- 학습에 쓰는 법: 학습 직전 정규화·dtype 변환·HWC→CHW 를 별도 연산 대신 하나로 합쳐 메모리 왕복 4회를 1회로

