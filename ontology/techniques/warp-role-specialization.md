# Split warps in a block into notify and dispatch roles to exchange metadata and transfer payload concurrently (`warp-role-specialization`)

- Category: `kernel-structure`
- Bottleneck: `latency-bound`, `low-occupancy`
- Repositories: 1

Also known as: Split warps within a block into notify and dispatch roles to exchange metadata and transfer payload concurrently

## Cases

### [deepseek-ai/DeepEP](../../analyses/deepseek-ai__DeepEP.md)

- Evidence: [deep_ep/include/deep_ep/impls/ep/dispatch.cuh · kNumNotifyWarps / kNumDispatchWarps branch](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/deep_ep/include/deep_ep/impls/ep/dispatch.cuh)
- Use in training: Split small control computation and large data movement by warp role within one kernel so they do not wait on each other
- Pitfalls: Comment warns that reordering roles breaks the thread_idx computation

```
// Different warp roles
if (warp_idx < kNumNotifyWarps) {
  ... rank_count computation, prefix sum (ptx::warp_inclusive_sum), then put_value
} else {
  const int dispatch_warp_idx = warp_idx - kNumNotifyWarps;
  ptx::tma_load_1d(tma_buffer.get_hidden_ptr(), ...);
```

