# Staging copies on a separate stream with two alternating slots, so step w's copy only conflicts with w-2's compute; even/odd events enforce order (`double-slot-copy-compute-overlap`)

- Category: `async-pipelining`
- Bottleneck: `gpu-idle`, `host-sync`, `pcie-transfer`
- Repositories: 1

Also known as: Staging copies on a separate stream alternating two slots so step w's copy only conflicts with step w-2's compute — even/odd events enforce order

## Cases

### [LMCache/LMCache](../../analyses/LMCache__LMCache.md)

- Evidence: [csrc/cuda/blend_kernels.cu · execute_cb_retrieve_plan (copy_done[2], compute_done[2])](https://github.com/LMCache/LMCache/blob/c8aea156c6f03d316825305415a9ca3926c3e740/csrc/cuda/blend_kernels.cu)
- Use in training: Overlap replay/data batch H2D with the previous step's training compute via double buffers + even/odd events
- Pitfalls: compute kernels stay on the caller stream so one completion event covers the whole plan

```
// Staging runs on a pool stream, overlapping the previous step's kernels on the caller's stream;
// the planner alternates slot halves so step w's staging only conflicts
// with step w-2 (ordered by the per-parity events below).
at::cuda::CUDAEvent copy_done[2];     // staging(w) finished, parity w%2
at::cuda::CUDAEvent compute_done[2];  // kernels(w) finished, parity w%2
```

