# microsoft/T-MAC

## Overview
CPU kernels for low-bit-weight LLMs. Table lookup instead of multiplication.

## Speed claims
| Claim | Source | Condition |
|---|---|---|
| 3B BitNet 20 tokens/s on 1 core, 48 on 4 cores, 4~5x over llama.cpp | README.md | Surface Laptop 7 |
| fast-aggregation extra 10~20 % | README.md | accuracy loss |

## Techniques
1. **LUT GEMM** (`lut-based-lowbit-gemv`) — `python/t_mac/intrins/lut_ctor.cc`, `tbl.cc`:
   The 16 ± combination sums of a group of 4 activations go into a table (only half computed using symmetry `lut[g] = -lut[15-g]`), the weight nibble = index, and 16 lanes are looked up at once with `vqtbl1q_u8`.
2. **Half-value addition summation** (`halving-add-fast-aggregation`): `vrhaddq_s8`, off by default.
3. **Shipping device-tuned kernels** (`autotuning-codegen-per-device`): `deploy/tuned/*/kcfg.ini`.

## Verification and measurement
`tests/test_acc.py` accuracy, tokens/s per thread, power mode fixed (the baseline is unstable under thermal throttling).

## Use in training
Edge inference of 1~2-bit quantized policies. fast-aggregation is judged by the evaluation score.

## Sources
- https://github.com/microsoft/T-MAC/blob/b7dd3dc51e69f7ebf25d6c1176f8824b2266eced/python/t_mac/intrins/tbl.cc
- https://github.com/microsoft/T-MAC/blob/b7dd3dc51e69f7ebf25d6c1176f8824b2266eced/python/t_mac/intrins/lut_ctor.cc
- https://github.com/microsoft/T-MAC/blob/b7dd3dc51e69f7ebf25d6c1176f8824b2266eced/README.md
