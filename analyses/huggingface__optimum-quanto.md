# huggingface/optimum-quanto

## Overview
A tensor-subclass quantization backend (int2/4/8, float8). Device-specific extensions (CUDA, MPS, XPU, HIP) are JIT-built. Maintenance mode: the README recommends torchao and bitsandbytes. relevance partial.

## Speed claims
None.

## Techniques
- HQQ (`tensor/optimizers/hqq_optimizer.py`): without data, the zero point is updated alternately 20 times with an lp (p=0.7) shrinkage operator, with β multiplied by 1.01 each time. The `float(mean)` host synchronization at every iteration is an anti-pattern.
- JIT extension cache (`library/extensions/extension.py`): the torch version is recorded in the build directory and rebuilt only when it differs.
- Copies of the Marlin and AWQ kernels + GPU repacking (`gptq_marlin_repack.cu`).

## Use in training
Custom kernels avoid recompilation with a version-keyed disk cache. If fast low-bit quantization without calibration data is needed, use HQQ.

## Anti-patterns
`float(tensor.mean())` inside the iteration loop, a one-thread-per-byte unpack kernel.

## Sources
- https://github.com/huggingface/optimum-quanto/blob/d0b252b64a93df68594cf8674818df509737c77b/optimum/quanto/tensor/optimizers/hqq_optimizer.py
- https://github.com/huggingface/optimum-quanto/blob/d0b252b64a93df68594cf8674818df509737c77b/optimum/quanto/library/extensions/extension.py
