# intel/neural-compressor

## Overview
Intel's model compression tool. Weight-only quantization (RTN, GPTQ, AWQ, TEQ, AutoRound), SmoothQuant, Gaudi FP8 (measure → scale → quantize), pruning and distillation.

## Speed claims
None (no repository numbers worth recording).

## Techniques
### 1. Power-of-two FP8 scale
The scale is rounded up to 2^ceil(log2 s) or matched to device-fixed scales (16^k, etc.). Dequantization becomes an exponent adjustment, so it reproduces exactly and is fast.

### 2. Low-bit integer packing
n-bit integers are bundled into int32 and the like with mask, shift and OR. On unpacking, sign extension is done with a left shift followed by an arithmetic right shift.

## Use in training
- The option of making FP8 training scales powers of two (up to 1 bit of precision lost, with gains in reproducibility and speed).
- Vectorize packing to do it at once.

## Anti-patterns
- accelerator.synchronize() for every column inside the pack_tensor_with_torch double loop: synchronization dominates the time.

## Sources
- https://github.com/intel/neural-compressor/blob/cc9be954feee38da6eb022eeff715755cf3dbe11/neural_compressor/torch/algorithms/fp8_quant/_core/scale_methods/round_scales_function.py
- https://github.com/intel/neural-compressor/blob/cc9be954feee38da6eb022eeff715755cf3dbe11/neural_compressor/torch/algorithms/weight_only/modules.py
