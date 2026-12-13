# NVIDIA/Model-Optimizer

## Overview
NVIDIA model optimization toolkit. Quantization (PTQ/QAT, INT8, FP8, NVFP4, MX), 2:4 weight sparsity, training-free attention sparsity, distillation and pruning, deployment checkpoint export.

## Speed claims
Repository figures are not recorded because they are mainly in documentation and examples.

## Techniques
### 1. skip-softmax tile skipping (BLASST)
Inside the flash-attention Triton kernel, if a tile has only rows whose maximum score is smaller than the running row maximum + a log2 threshold, the softmax, V load and BMM2 for that tile are all skipped. The decision is made per tile with a single tl.min.

### 2. N:M softmax sparsity: boolean top-N
The top N of 4 elements are decided with 6 comparisons and AND/OR majority voting. It finishes in registers with no integer conversion or sorting.

### 3. FP8 max calibration and fake quantization
amax is collected as a per-axis running maximum, and E4M3 fake quantization uses 448/amax. The CUDA extension provides separate kernels for single-scale and per-axis scale. However, the assert in collect synchronizes the host every time.

## Use in training
- Reducing long-context inference cost: calibrate only the skip-softmax threshold, without retraining.
- Small-group top-k masks use a branch-free comparison network.
- When putting calibration code in a training loop, remove the assert synchronization.

## Anti-patterns
- A torch.any assert on every batch = GPU idle.

## Sources
- https://github.com/NVIDIA/Model-Optimizer/blob/2d4efa1e8a8bbc726079cf5e650813f930b66181/modelopt/torch/kernels/sparsity/attention/skip_softmax_helpers.py
- https://github.com/NVIDIA/Model-Optimizer/blob/2d4efa1e8a8bbc726079cf5e650813f930b66181/modelopt/torch/quantization/calib/max.py
- https://github.com/NVIDIA/Model-Optimizer/blob/2d4efa1e8a8bbc726079cf5e650813f930b66181/modelopt/torch/quantization/tensor_quant.py
