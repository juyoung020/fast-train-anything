# google-ai-edge/litert-torch analysis

## Overview
A PyTorch → LiteRT converter, with an export path for generative models (HF) (export_hf). Commit `fa6b3d3`.

## Techniques
1. **Fixed KV cache + dynamic_update_slice** (`export_hf/core/cache.py`). The K sequence axis can be either (S,H)/(H,S) (`k_ts_idx`), and on the GPU a composite operation is used.
2. **Parallel projection fusion** (`fused_linear.py`): qkv, gate/up.
3. **Per-operator quantization recipes** (`quantization.py`).

## Sources
- https://github.com/google-ai-edge/litert-torch/blob/fa6b3d3f4f342a3fa0d1accf4f3ced47e47adbfe/litert_torch/generative/export_hf/core/cache.py
- https://github.com/google-ai-edge/litert-torch/blob/fa6b3d3f4f342a3fa0d1accf4f3ced47e47adbfe/litert_torch/generative/export_hf/core/fused_linear.py
- https://github.com/google-ai-edge/litert-torch/blob/fa6b3d3f4f342a3fa0d1accf4f3ced47e47adbfe/litert_torch/generative/export_hf/core/quantization.py
