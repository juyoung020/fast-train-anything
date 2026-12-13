# Issue communication first, run the epilogue (copy, reduction) at the wait where the result is needed (`deferred-epilogue-overlap`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `host-sync`
- Repositories: 1

Also known as: Issue communication first and run the epilogue (copy, reduction) at wait where results are needed

## Cases

### [deepseek-ai/DeepEP](../../analyses/deepseek-ai__DeepEP.md)

- Evidence: [README.md · defer_epilogue=True / async_with_compute_stream / EventOverlap](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/README.md), [deep_ep/include/deep_ep/impls/ep/dispatch_copy_epilogue.cuh · dispatch copy epilogue](https://github.com/deepseek-ai/DeepEP/blob/091d508330867de3e77c00c2c1afda14bb6e1219/deep_ep/include/deep_ep/impls/ep/dispatch_copy_epilogue.cuh)
- Use in training: In distributed training, structure code to interleave independent compute between a communication call and use of its result
- Pitfalls: The first wait's return value must be kept (later waits do not recompute)
- Pitfalls: With do_cpu_sync=False the full output capacity is allocated and part is invalid

