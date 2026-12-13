# DEEPX-AI/dx-compiler analysis

## Overview
DX-COM installation, documentation and agent skills. The compiler itself is a binary. Commit `3213281`.

## Speed claims
| Claim | Source | Notes |
|---|---|---|
| GPU quantization shortens compile time 2–5x | .deepx/toolsets/config-schema.md | Compile time |

## Techniques
1. **PPU post-processing**: confidence filter and argmax on the NPU, only NMS on the CPU. conf_thres is fixed at compile time.
2. **Declared preprocessing chain**: the same chain for calibration and inference.
3. **Calibration method selection**: ema/minmax/iqr, try 1~1000 samples.
4. **Batch-1 and static-shape check**.
5. Q-PRO(DXQ-P0~P5), QAT(Q-Master).

## Sources
- https://github.com/DEEPX-AI/dx-compiler/blob/3213281dc77030eeaf4d9d12c058d303a1c7ac05/.deepx/toolsets/config-schema.md
- https://github.com/DEEPX-AI/dx-compiler/blob/3213281dc77030eeaf4d9d12c058d303a1c7ac05/.deepx/memory/common_pitfalls.md
