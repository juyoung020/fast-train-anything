# thu-ml/SageAttention analysis

## Overview
INT8/FP8 quantized attention (SageAttention 1/2/2++). It is for inference, but the accuracy corrections for low-precision matrix multiplication (smoothing, two-stage accumulation, per-fragment scales) are also useful for training kernels. Commit read `eed55af`.

## Speed claims
| Claim | Source |
|---|---|
| RTX5090 560T, 2.7x FA2 | README.md |
| Same speed as FA3-FP8 on Hopper, with better accuracy | README.md |

## Techniques
1. **smooth-K** (`sageattention/core.py`): subtract `km = k.mean(seq)` and then INT8. The softmax is invariant to a row shift → the output is identical, and only the LSE is corrected.
2. **Two-stage accumulation**: on sm89, where the FP8 PV MMA accumulator is inaccurate, `fp32+fp16`; on sm90, `fp32+fp32`; sm120 is accurate so it is simple.
3. **Warp/thread-level scales**: dequantization in registers.
4. **Automatic selection of the architecture-specific path**.

## Use in training
For FP8/INT8 training GEMMs, reduce the range with a result-preserving shift (subtracting the mean), and promote after checking the hardware accumulation precision.

## Sources
- https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/sageattention/core.py
- https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/csrc/qattn/qk_int_sv_f8_cuda_sm89.cuh
- https://github.com/thu-ml/SageAttention/blob/eed55afe8c3213a2e32a7d6aec150fd79d6e49f5/README.md
