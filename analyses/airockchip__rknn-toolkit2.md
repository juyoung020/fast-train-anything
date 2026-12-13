# airockchip/rknn-toolkit2 analysis

## Overview
Rockchip NPU conversion and quantization tools. The core is a binary wheel, and the public parts are examples and documentation. Commit `2c72317`.

## Techniques
1. **Normalization in the model**: with `rknn.config(mean_values, std_values, quant_img_RGB2BGR)` the NPU takes the original uint8 input.
2. **Two-stage mixed quantization**: step1 produces per-layer entire/single cosine and Euclidean errors and a cfg, the user designates layers, and step2 builds.
3. **AutoSparsity**: one line in the training loop.

## Anti-patterns
- Source is closed, so verification is impossible.

## Sources
- https://github.com/airockchip/rknn-toolkit2/blob/2c723177a94fac65cbc036d722907ddbc91980cf/rknn-toolkit2/examples/functions/hybrid_quant/step1.py
- https://github.com/airockchip/rknn-toolkit2/blob/2c723177a94fac65cbc036d722907ddbc91980cf/rknn-toolkit2/examples/functions/hybrid_quant/README.md
- https://github.com/airockchip/rknn-toolkit2/blob/2c723177a94fac65cbc036d722907ddbc91980cf/rknn-toolkit2/examples/functions/multi_batch/test.py
- https://github.com/airockchip/rknn-toolkit2/blob/2c723177a94fac65cbc036d722907ddbc91980cf/autosparsity/README.md
