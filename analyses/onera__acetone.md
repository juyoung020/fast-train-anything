# onera/acetone

commit `bc1c2c6063d7cd82c0c46147f15e9424ee846cb8` · LGPL-3.0 · Python→C · relevance: partial

## Overview
A neural-network C code generator for safety-critical embedded systems (ECRTS'22). It parses Keras, ONNX and NNet models and produces static C code, a Makefile and test datasets from per-layer mustache templates. The goal is predictability (static memory, WCET analysis).

## Speed claims
None (the README only has semantic-preservation experiments).

## Techniques
1. **Template C generation (template-dsl-backends)**: `generator/neural_network.py` renders `templates/layers/*/*.c.tpl` with pystache, `templates/AVX512VNNI/` per target.
2. **Convolution algorithm variants (conv-algorithm-variants, new technique)**: `layers/convolution/README.md` "From the slowest to the fastest": 6loops → im2col+GEMM (nn/nt/tn/tt) → channel-block direct → indirect GEMM, 3×3 Winograd F(2,2,3,3) HWC block K templates. "On AVX512, best output channel is 64 ... Shall be evaluated on target HW with smaller caches."
3. **Pattern fusion (pattern-match-subgraph-fusion, new technique)**: `pattern_matching/patterns/FuseConvBatchNorm.py` `alpha = scale/sqrt(var+eps)` fold weights and biases, FuseActivationLayers, FuseMatMulAdd, FuseSigmoidMul. Only when `optimization=True`.
4. **Liveness-based buffer reuse (liveness-buffer-reuse, new technique)**: `graph/graph_interpretor.py` `assign_liveliness_index`: the index of a preceding output whose consumers have all run is returned and reused, number of buffers = `max_path`.
5. **hex floating-point comparison (reference-parity-test)**: `cli/compare.py` `compare_floats(eps=128·DBL_EPSILON)`, `float.fromhex`.

## Use in training
Code generation for small policy-network deployment and fast CPU inference, BN folding, static buffer reuse, and hex-output comparison for porting verification.

## Sources
- https://github.com/onera/acetone/blob/bc1c2c6063d7cd82c0c46147f15e9424ee846cb8/src/acetone_nnet/graph/graph_interpretor.py
- https://github.com/onera/acetone/blob/bc1c2c6063d7cd82c0c46147f15e9424ee846cb8/src/acetone_nnet/generator/layers/convolution/README.md
- https://github.com/onera/acetone/blob/bc1c2c6063d7cd82c0c46147f15e9424ee846cb8/src/acetone_nnet/pattern_matching/patterns/FuseConvBatchNorm.py
- https://github.com/onera/acetone/blob/bc1c2c6063d7cd82c0c46147f15e9424ee846cb8/src/acetone_nnet/cli/compare.py
- https://github.com/onera/acetone/blob/bc1c2c6063d7cd82c0c46147f15e9424ee846cb8/src/acetone_nnet/templates/layers/Conv/template_Conv3x3_winograd.c.tpl
