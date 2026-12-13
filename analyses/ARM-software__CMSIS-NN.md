# ARM-software/CMSIS-NN analysis

## Overview
Neural-network kernel library for Cortex-M. int8/int16 (TFLite quantization spec) and int4 weights, experimental fp16/fp32 (Helium). One file per function, three implementation levels: pure C → DSP → MVE. Bit-identical to the TFLM reference. Commit `f71cc00`.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| No quantitative figures | README.md | Support table only |

## Techniques
1. **Folding the zero-point contribution into the bias** (`arm_nn_mat_mult_nt_t_s8.c`). Row sum of weights × lhs_offset + bias is the accumulator's initial value. The inner loop is a pure int8 dot product.
2. **SXTB16+SMLAD**: one 32-bit load (int8×4) is expanded into even/odd 16-bit pairs, and two SMLADs give 4 MACs. 2x2 output block, 16-column unroll.
3. **Fixed-point requantization** (`arm_nnsupportfunctions.h::arm_nn_requantize`). Q31 multiplier + shift. Three versions: single rounding, double rounding, inline asm. The MVE version uses `vqdmulhq_n_s32` + `vrshlq_s32`.
4. **Version per ISA level**: `ARM_MATH_MVEI` / `ARM_MATH_DSP` / pure C.
5. **Offline NTxN rearrangement of float weights**: removes the gather on MVE.

## Verification and measurement
Bit-exact comparison against test vectors generated with the TFLite interpreter (Tests/UnitTest).

## Use in training
When exporting an int8 policy to an MCU or NPU, use zero-point folding and Q31 requantization as they are, and verify the integer path by bit comparison with the reference implementation.

## Sources
- https://github.com/ARM-software/CMSIS-NN/blob/f71cc0028b81cfc68e9251368e0fc35d62cf15ff/Source/NNSupportFunctions/arm_nn_mat_mult_nt_t_s8.c
- https://github.com/ARM-software/CMSIS-NN/blob/f71cc0028b81cfc68e9251368e0fc35d62cf15ff/Include/arm_nnsupportfunctions.h
- https://github.com/ARM-software/CMSIS-NN/blob/f71cc0028b81cfc68e9251368e0fc35d62cf15ff/README.md
