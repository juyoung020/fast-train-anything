# Pinned and GPU buffers only grow, never shrink (no reallocation or device sync); only host buffers have a shrink threshold (`grow-only-buffer-reuse`)

- Category: `memory-layout`
- Bottleneck: `host-sync`, `memory-capacity`
- Repositories: 1

Also known as: Pinned and GPU buffers only grow when needed and never shrink (removing reallocation and device sync); only host buffers have a shrink threshold

## Cases

### [NVIDIA/DALI](../../analyses/NVIDIA__DALI.md)

- Evidence: [docs/advanced_topics_performance_tuning.rst · Memory Consumption / shrink threshold / growth factor](https://github.com/NVIDIA/DALI/blob/f0763b404c0dcc223d2e4c23c298ee9b489251f0/docs/advanced_topics_performance_tuning.rst)
- Use in training: Allocate rollout/observation buffers once at max size and reuse them, removing cudaFree/cudaFreeHost from the step loop
- Pitfalls: Non-contiguous (per-sample) CPU batches can grow up to max sample size x batch count

```
Allocating and freeing GPU and host page-locked (or pinned) memory require
device synchronization. As a result, when possible, DALI avoids reallocating
The buffers ... will only grow when the existing buffer is too small
```

