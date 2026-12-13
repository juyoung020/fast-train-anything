# hpcaitech/ColossalAI — Gemini chunk memory manager

## Overview
Plugin-style parallel training. The unique techniques that do not overlap with other frameworks are Gemini (chunks + GPU/CPU placement based on memory statistics) and NEON CPU Adam.

## Techniques
1. **Chunk-based heterogeneous placement** (`zero/gemini/placement_policy.py`, `chunk/chunk.py`): track non-model data memory during warm-up steps → in the steady phase predict the demand of the next interval with `next_period_non_model_data_usage` → evict to the CPU, starting from the chunk whose next use is furthest away, by the shortfall. `max_prefetch` chunks are prefetched to the GPU asynchronously.
2. **NEON Adam** (`extensions/csrc/kernel/arm/cpu_adam_arm.cpp`): float32x4 vfmaq/vsqrtq/vdivq, fp16 load conversion, TILE+OpenMP.
3. ZeRO plugins.

## Use in training
When GPU memory is exceeded: "eviction by next-use time + prefetch". An elementwise loop template for ARM CPUs.

## Sources
- https://github.com/hpcaitech/ColossalAI/blob/5c50b03a0f770adb0accb193d1e44ba3f82bd0b4/colossalai/zero/gemini/placement_policy.py
- https://github.com/hpcaitech/ColossalAI/blob/5c50b03a0f770adb0accb193d1e44ba3f82bd0b4/colossalai/zero/gemini/chunk/chunk.py
- https://github.com/hpcaitech/ColossalAI/blob/5c50b03a0f770adb0accb193d1e44ba3f82bd0b4/extensions/csrc/kernel/arm/cpu_adam_arm.cpp
