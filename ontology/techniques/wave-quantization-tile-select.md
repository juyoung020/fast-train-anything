# 텐서코어 정렬(128B/원소크기 배수)·출력 타일(128x256) 배수·타일 수가 SM 수 배수(꽉 찬 마지막 웨이브)인 형상 선택 (`wave-quantization-tile-select`)

- 분류: `autotuning`
- 병목: `load-imbalance`, `low-occupancy`, `tail-latency`, `tensor-core-underuse`
- 사용 저장소: 3개

다른 이름: GEMM 타일·split-k 후보를 (총 웨이브 수 - 소수 웨이브 수)로 점수 매겨 마지막 웨이브 유휴를 최소화 / 블록 수가 SM 수의 1 웨이브 미만이면 타일을 줄여 점유 회복 / 텐서코어 정렬(128B/원소크기 배수)·출력 타일(128x256) 배수·타일 수가 SM 수 배수(꽉 찬 마지막 웨이브)인 형상 선택

## 사례

### [NVIDIA/TensorRT-LLM](../../analyses/NVIDIA__TensorRT-LLM.md)

- 근거: [cpp/tensorrt_llm/kernels/cutlass_kernels/cutlass_heuristic.cpp · estimate_best_config_from_occupancies](https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/tensorrt_llm/kernels/cutlass_kernels/cutlass_heuristic.cpp)
- 학습에 쓰는 법: 직접 고른 GEMM 타일이 SM 수에 맞지 않아 마지막 웨이브가 비는지 이 식으로 먼저 계산한다
- 함정: 점수가 같으면 더 깊은 파이프라인·작은 split-k·작은 M 타일을 선호(동률 규칙)
- 함정: n >= SM수*256 이면 split-k 를 끈다

```
int const ctas_per_wave = occupancy * multi_processor_count;
int const ctas_for_problem = ctas_in_m_dim * ctas_in_n_dim * split_k_factor;
int const num_waves_total = (ctas_for_problem + ctas_per_wave - 1) / ctas_per_wave;
float const num_waves_fractional = ctas_for_problem / float(ctas_per_wave);
float const current_score = float(num_waves_total) - num_waves_fractional;
```

### [bitsandbytes-foundation/bitsandbytes](../../analyses/bitsandbytes-foundation__bitsandbytes.md)

- 근거: [csrc/gemm_4bit_sm80.cu · launch_tile 휴리스틱](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/csrc/gemm_4bit_sm80.cu)
- 학습에 쓰는 법: 작은 배치 GEMM(롤아웃 정책 추론)에서 타일 수가 SM 수보다 적으면 타일을 쪼갠다
- 함정: 저대역폭 sm86 의 tall-K 에서는 반대로 큰 타일(128x128)이 B 대역폭을 더 잘 상각

```
// High-SM sm120 below 1 wave: MT=64 is severely under-subscribed.
// MT=32 doubles M-block count and recovers occupancy.
else if (high_sm_sm120 && blocks_64x64 < num_sms)
    mt = 32;
```

### [stas00/ml-engineering](../../analyses/stas00__ml-engineering.md)

- 근거: [compute/accelerator/benchmarks/mamf-finder.py · auto-search helpers, wave_efficiency, gemm_tile_hint = (128, 256)](https://github.com/stas00/ml-engineering/blob/7b17635e552bbdb6625509951bd1f8afc9900676/compute/accelerator/benchmarks/mamf-finder.py)
- 학습에 쓰는 법: 은닉 크기·배치×시퀀스를 SM 수·타일에 맞추면 같은 모델이 더 높은 TFLOPS(정책망 폭 선택에도 적용)
- 함정: 타일 힌트는 대략값(cuBLAS 실제 타일은 형상마다 다름), NVIDIA에서만 검증

```
#   1. Tensor-core alignment: M, N, K are multiples of `128 bytes / dtype_size` elements.
#   2. Tile quantization:     the MxN output divides evenly into the kernel's tile
#   3. Wave quantization:     the number of output tiles is a multiple of the compute-unit count
# K only sets the arithmetic intensity; it never appears in the tile/wave math
```

