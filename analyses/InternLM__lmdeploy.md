# InternLM/lmdeploy — TurboMind serving engine

## Overview
C++ TurboMind (kernels written directly) + PyTorch engine. A single attention kernel selects among multiple MMA shapes (16816, 1688, 884, 81616, SIMT) and sm70/sm80 main loops via templates.

## Techniques
1. **Online KV quantization**: `attention/quantization.h` warp_stats: warp-shuffle min/max → scale=(max-min)/(2^b-1), zero point chosen by integer rounding. Dequantization subtracts 1024 after `__byte_perm(src, 0x64000000, 0x7170)` (fp16), uses the 0x47 magic for fp32, and lop3 for int4.
2. **split decode**: `cta_map.h` grid z = split_cnt*h_cta_cnt, merged with `reduce.h`.
3. **GEMM dispatch cache**: `gemm/dispatch_cache.cu`: GemmDesc → best-config map, saved to a file with Export/Import.
4. **Signal thread**: `engine/gateway.cc`: the request queue is per DP rank, and Python callbacks are batched with signal_buffer_.take_all and run on a dedicated thread.

## Use in training
- File cache of autotuning results; callbacks and logging are batched on a separate thread.

## Sources
- https://github.com/InternLM/lmdeploy/blob/3ce1cb114fb24ba0c591fc8264f6d3e66c50f3f2/src/turbomind/kernels/attention/quantization.h
- https://github.com/InternLM/lmdeploy/blob/3ce1cb114fb24ba0c591fc8264f6d3e66c50f3f2/src/turbomind/kernels/attention/cta_map.h
- https://github.com/InternLM/lmdeploy/blob/3ce1cb114fb24ba0c591fc8264f6d3e66c50f3f2/src/turbomind/kernels/gemm/dispatch_cache.cu
- https://github.com/InternLM/lmdeploy/blob/3ce1cb114fb24ba0c591fc8264f6d3e66c50f3f2/src/turbomind/engine/gateway.cc
