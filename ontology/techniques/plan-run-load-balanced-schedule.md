# CPU builds a work-split plan from batch lengths into pinned buffers with async copy; the GPU kernel (run) only reads the plan (`plan-run-load-balanced-schedule`)

- Category: `scheduling-batching`
- Bottleneck: `host-sync`, `load-imbalance`, `preprocessing-cost`
- Repositories: 1

Also known as: Build a work-partitioning plan on the CPU from batch length info, async-copy via page-locked buffer; the GPU kernel (run) only reads the plan

## Cases

### [flashinfer-ai/flashinfer](../../analyses/flashinfer-ai__flashinfer.md)

- Evidence: [include/flashinfer/attention/scheduler.cuh · PrefillPlan / DecodePlan / CopyToPageLockedBuffer](https://github.com/flashinfer-ai/flashinfer/blob/a27e4bdf46a97cbcb71cadc738245ab9041f8166/include/flashinfer/attention/scheduler.cuh)
- Use in training: Compute work partitioning for variable-length episode batches on the CPU once per step and hand it to the GPU via pinned async copy
- Pitfalls: Plan once when the batch composition changes, not per layer — layers must share the plan to hide CPU cost

```
CopyToPageLockedBuffer(page_locked_int_buffer, offset, vec);    // plan result into pinned buffer
FLASHINFER_CUDA_CALL(cudaMemcpyAsync(int_buffer, page_locked_int_buffer, int_workspace_size_out,
                                     cudaMemcpyHostToDevice, stream));
```

