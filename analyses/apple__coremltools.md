# apple/coremltools analysis

## Overview
Core ML conversion and compression tools (MIL graph passes, optimize.torch/coreml). The execution engine is closed. Commit `a207b1a`.

## Techniques
1. **Constant-folding passes** (`passes/defs/optimize_conv.py`, `optimize_linear.py`): conv+BN/bias/scale, pad+conv, linear+add, matmul+add→linear. Repeated until there is no change.
2. **Sensitivity-weighted k-means (SqueezeLLM)** (`palettization/sensitive_k_means.py`): Fisher approximation through a squared-gradient hook.
3. **DKM palettization during training / post-training palettization**.

## Sources
- https://github.com/apple/coremltools/blob/a207b1a3452eafe02f2d870f486287834af2c82d/coremltools/converters/mil/mil/passes/defs/optimize_conv.py
- https://github.com/apple/coremltools/blob/a207b1a3452eafe02f2d870f486287834af2c82d/coremltools/converters/mil/mil/passes/defs/optimize_linear.py
- https://github.com/apple/coremltools/blob/a207b1a3452eafe02f2d870f486287834af2c82d/coremltools/optimize/torch/palettization/sensitive_k_means.py
- https://github.com/apple/coremltools/blob/a207b1a3452eafe02f2d870f486287834af2c82d/coremltools/optimize/torch/palettization/_efficient_kmeans.py
