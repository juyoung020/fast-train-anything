# Instrumentation function pointers are NULL when no tool is injected: annotation cost is one branch, init is one atomic call (`null-injection-zero-cost-annotation`)

- Category: `diagnose`
- Bottleneck: `lock-contention`, `measurement-error`
- Repositories: 1

Also known as: Instrumentation function pointers are NULL when no tool is injected - annotation call cost is a single branch, initialization is atomic and happens once

## Cases

### [NVIDIA/NVTX](../../analyses/NVIDIA__NVTX.md)

- Evidence: [c/include/nvtx3/nvtxDetail/nvtxImplCore.h · nvtxMarkEx (nvtxGlobals.*_impl_fnptr)](https://github.com/NVIDIA/NVTX/blob/aeda87dd3a913acce29407b6555ddebff98a9e53/c/include/nvtx3/nvtxDetail/nvtxImplCore.h), [c/include/nvtx3/nvtxDetail/nvtxInit.h · nvtxInitOnce, NVTX_INJECTION64_PATH](https://github.com/NVIDIA/NVTX/blob/aeda87dd3a913acce29407b6555ddebff98a9e53/c/include/nvtx3/nvtxDetail/nvtxInit.h)
- Use in training: Keep env-step, rollout and update ranges always annotated in training code and let Nsight be injected only when profiling
- Pitfalls: ThreadSanitizer reports the intended race
- Pitfalls: Can be compiled out entirely with the NVTX_DISABLE macro

```
nvtxMarkEx_impl_fntype local = NVTX_VERSIONED_IDENTIFIER(nvtxGlobals).nvtxMarkEx_impl_fnptr;
if (local != NVTX_NULLPTR)
    (*local)(eventAttrib);
// No memory barrier on the pointer read (performance); if the value is stale, the init path issues the barrier again
```

