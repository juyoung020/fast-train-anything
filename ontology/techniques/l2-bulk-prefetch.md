# Prefetch soon-needed weight and KV ranges into L2 with cp.async.bulk.prefetch.L2 (`l2-bulk-prefetch`)

- Category: `async-pipelining`
- Bottleneck: `latency-bound`, `memory-bandwidth`
- Repositories: 1

Also known as: Prefetch soon-to-be-read weight and KV ranges into L2 with cp.async.bulk.prefetch.L2

## Cases

### [sgl-project/sglang](../../analyses/sgl-project__sglang.md)

- Evidence: [python/sglang/kernels/jit/csrc/speculative/l2_prefetch.cuh · l2_prefetch_kernel](https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/kernels/jit/csrc/speculative/l2_prefetch.cuh)
- Use in training: Load small weights the next kernel will read (e.g., a draft model) into L2 while the previous kernel runs (sm90+)
- Pitfalls: It is only a hint and completion cannot be awaited - exceeding L2 capacity evicts other data

```
// A prefetch is a hint: it returns no data and has no completion to wait on
asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(addr), "r"(bytes) : "memory");
```

