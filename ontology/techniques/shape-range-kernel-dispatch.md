# Generate different schedules per symbolic (batch) range (GEMV for batch 2/4, Matmul above) and branch with a thread-invariant If inside the kernel (`shape-range-kernel-dispatch`)

- Category: `codegen`
- Bottleneck: `low-occupancy`, `tensor-core-underuse`
- Repositories: 1

Also known as: Generate different schedules per symbolic-variable (batch) range (GEMV for batch 2 and 4, Matmul above that) and branch with a thread-invariant If inside the kernel

## Cases

### [mlc-ai/mlc-llm](../../analyses/mlc-ai__mlc-llm.md)

- Evidence: [python/mlc_llm/compiler_pass/low_batch_specialization.py · LowBatchGemvSpecialize](https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/python/mlc_llm/compiler_pass/low_batch_specialization.py)
- Use in training: Handle small-batch (1-8) evaluation/decode and large training batches with different schedules from one kernel source
- Pitfalls: The branch condition must be thread-invariant so there is no warp divergence (gpu_thread_invariant)
- Pitfalls: Applied only when there is exactly one symbolic variable

```
low_batch_range = [2, 8]
buckets = [2, 4]
...
body = tvm_tirx.ir.If(
    tirx.op.gpu_thread_invariant(sym_var <= range_limit),
    low_batch_funcs[i].body, ...
```

