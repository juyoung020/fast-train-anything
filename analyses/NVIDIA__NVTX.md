# NVIDIA/NVTX

## Overview
A range/mark instrumentation API read by Nsight Systems, Nsight Compute and others (header-only C, C++ RAII wrapper, Python bindings). Actual recording happens only when the tool injects the injection library via `NVTX_INJECTION64_PATH`.

## Techniques
- `null-injection-zero-cost-annotation`: the function pointers of `nvtxGlobals` start as the init function → `nvtxInitOnce` initializes once with CAS, and they are NULL if nothing is injected. Subsequent calls only check the pointer for NULL. Reading the pointer has no barrier (an intended benign race).
- `registered-string-handles`: `registered_string::get<tag>()`, `domain::get<tag>()`, `scoped_range`.

## Use in training
Keep `torch.cuda.nvtx.range_push("env_step")` etc. in permanently and collect only with `nsys profile`. Range names are fixed strings.

## Sources
- https://github.com/NVIDIA/NVTX/blob/aeda87dd3a913acce29407b6555ddebff98a9e53/c/include/nvtx3/nvtxDetail/nvtxImplCore.h
- https://github.com/NVIDIA/NVTX/blob/aeda87dd3a913acce29407b6555ddebff98a9e53/c/include/nvtx3/nvtxDetail/nvtxInit.h
- https://github.com/NVIDIA/NVTX/blob/aeda87dd3a913acce29407b6555ddebff98a9e53/c/include/nvtx3/nvtx3.hpp
