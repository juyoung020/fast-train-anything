# Pick shapes aligned for tensor cores (multiples of 128B/element size), output-tile (128x256) multiples, and tile counts that are multiples of the SM count (full last wave) (`wave-quantization-tile-select`)

- Category: `autotuning`
- Bottleneck: `load-imbalance`, `low-occupancy`, `tail-latency`, `tensor-core-underuse`
- Repositories: 3

Also known as: Choose shapes aligned to tensor cores (multiples of 128B/element size), multiples of the output tile (128x256), and with tile count a multiple of the SM count (full last wave) / If block count is under one wave of SMs, shrink tiles to recover occupancy / Score GEMM tile and split-k candidates by (total waves - fractional waves) to minimize last-wave idle

## Cases

### [NVIDIA/TensorRT-LLM](../../analyses/NVIDIA__TensorRT-LLM.md)

- Evidence: [cpp/tensorrt_llm/kernels/cutlass_kernels/cutlass_heuristic.cpp · estimate_best_config_from_occupancies](https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/tensorrt_llm/kernels/cutlass_kernels/cutlass_heuristic.cpp)
- Use in training: Use this formula first to check whether a hand-picked GEMM tile leaves the last wave empty for the SM count
- Pitfalls: On equal scores prefer deeper pipelines, smaller split-k and smaller M tiles (tie rule)
- Pitfalls: If n >= SM count*256, split-k is turned off

```
int const ctas_per_wave = occupancy * multi_processor_count;
int const ctas_for_problem = ctas_in_m_dim * ctas_in_n_dim * split_k_factor;
int const num_waves_total = (ctas_for_problem + ctas_per_wave - 1) / ctas_per_wave;
float const num_waves_fractional = ctas_for_problem / float(ctas_per_wave);
float const current_score = float(num_waves_total) - num_waves_fractional;
```

### [bitsandbytes-foundation/bitsandbytes](../../analyses/bitsandbytes-foundation__bitsandbytes.md)

- Evidence: [csrc/gemm_4bit_sm80.cu · launch_tile heuristic](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/csrc/gemm_4bit_sm80.cu)
- Use in training: In small-batch GEMMs (rollout policy inference), split tiles when tile count is below SM count
- Pitfalls: Conversely, on low-bandwidth sm86 with tall K, large tiles (128x128) amortize B bandwidth better

```
// High-SM sm120 below 1 wave: MT=64 is severely under-subscribed.
// MT=32 doubles M-block count and recovers occupancy.
else if (high_sm_sm120 && blocks_64x64 < num_sms)
    mt = 32;
```

### [stas00/ml-engineering](../../analyses/stas00__ml-engineering.md)

- Evidence: [compute/accelerator/benchmarks/mamf-finder.py · auto-search helpers, wave_efficiency, gemm_tile_hint = (128, 256)](https://github.com/stas00/ml-engineering/blob/7b17635e552bbdb6625509951bd1f8afc9900676/compute/accelerator/benchmarks/mamf-finder.py)
- Use in training: Fitting hidden size and batch x sequence to the SM count and tiles gives higher TFLOPS for the same model (also applies to choosing policy-network widths)
- Pitfalls: Tile hints are approximate (the actual cuBLAS tile differs per shape) and verified only on NVIDIA

```
#   1. Tensor-core alignment: M, N, K are multiples of `128 bytes / dtype_size` elements.
#   2. Tile quantization:     the MxN output divides evenly into the kernel's tile
#   3. Wave quantization:     the number of output tiles is a multiple of the compute-unit count
# K only sets the arithmetic intensity; it never appears in the tile/wave math
```

