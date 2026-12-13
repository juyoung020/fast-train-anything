# mit-han-lab/tinyengine analysis

## Overview
The MCU inference and training engine of MCUNet (NeurIPS 2020/2021/2022). A Python code generator (code_generator) + C kernels (TinyEngine). Research code stagnant since 2024-11. Commit `47bb283`.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| Speed 1.1–18.6x, peak memory reduced 1.3–3.6x | README.md | STM32H743, versus TFLM, CMSIS-NN and X-CUBE-AI |
| MobileNetV2 peak memory reduced 8x (patch-based) | README.md | |

## Techniques
1. **In-place depthwise** (`patchpadding_depthwise_kernel3x3_stride1_inplace_CHW.c`). One channel is moved into a temporary buffer including padding (HWC→CHW), and that channel's output is written over the input. Peak = 1 activation + 1 channel.
2. **Patch-based inference** (`code_generator/PatchBasedUtil.py`). Runs in spatial patches up to the split point, with padding computed from the receptive field. Overlap is recomputed.
3. **Whole-topology memory schedule** (`GeneralMemoryScheduler.py`). In-place operations use the same buffer index, peak = arena peak + im2col + kernel buffer.
4. **Per-layer specialized code generation** + operator fusion, HWC→CHW weight transformation and unrolling (README list).

## Anti-patterns
- No tests, research code stagnant.

## Sources
- https://github.com/mit-han-lab/tinyengine/blob/47bb283ce9d7e33c6fea623b3792726046dc9cfa/README.md
- https://github.com/mit-han-lab/tinyengine/blob/47bb283ce9d7e33c6fea623b3792726046dc9cfa/TinyEngine/src/kernels/int_forward_op/patchpadding_depthwise_kernel3x3_stride1_inplace_CHW.c
- https://github.com/mit-han-lab/tinyengine/blob/47bb283ce9d7e33c6fea623b3792726046dc9cfa/code_generator/PatchBasedUtil.py
- https://github.com/mit-han-lab/tinyengine/blob/47bb283ce9d7e33c6fea623b3792726046dc9cfa/code_generator/GeneralMemoryScheduler.py
