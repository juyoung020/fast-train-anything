# apple-aiml-research/ml-stable-diffusion analysis

## Overview
Converts SD to Core ML (torch2coreml.py) and runs it as a Swift package. ANE-optimized attention, palette compression and graph partitioning. Commit `ea2805d`.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| iPhone 14 Pro Max 2.69 iter/s, 7.9 s end to end | README.md | SD2.1 base 512, 6-bit, iOS 17 beta |
| SDXL Unet 4.04-bit mixed palette | README.md | MBP recipe |

## Techniques
1. **SPLIT_EINSUM (V2)** (`attention.py`). Per-head einsum + query chunks of 512. Falls back to v1 for short sequences.
2. **exp2 softmax decomposition**: subtract max, x/ln2, exp2, multiply by the reciprocal.
3. **k-means palettization** (`fake_palettize`): LUT per output/input channel group.
4. **Mixed-bit recipe** (`build_recipe`): choose the lowest bit width whose single-layer compression PSNR ≥ threshold, and check the cumulative curve.
5. **Weight-size bisection chunks** (`chunk_mlprogram.py`): boundary tensors cast to fp32, outputs compared.

## Anti-patterns
- reduceMemory adds +2 s latency. Measured on a beta OS.

## Sources
- https://github.com/apple-aiml-research/ml-stable-diffusion/blob/ea2805dc1945be20561c77e5f6d1d9a5a637cda2/python_coreml_stable_diffusion/attention.py
- https://github.com/apple-aiml-research/ml-stable-diffusion/blob/ea2805dc1945be20561c77e5f6d1d9a5a637cda2/python_coreml_stable_diffusion/mixed_bit_compression_pre_analysis.py
- https://github.com/apple-aiml-research/ml-stable-diffusion/blob/ea2805dc1945be20561c77e5f6d1d9a5a637cda2/python_coreml_stable_diffusion/chunk_mlprogram.py
- https://github.com/apple-aiml-research/ml-stable-diffusion/blob/ea2805dc1945be20561c77e5f6d1d9a5a637cda2/README.md
