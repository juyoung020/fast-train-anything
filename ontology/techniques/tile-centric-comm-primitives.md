# Per-tile wait/consume_token/notify as compiler primitives (communication dependencies expressed as data dependencies) (`tile-centric-comm-primitives`)

- Category: `communication-overlap`
- Bottleneck: `communication`, `developer-time`
- Repositories: 1

Also known as: Tile-level wait/consume_token/notify as compiler primitives (express communication dependencies as data dependencies)

## Cases

### [ByteDance-Seed/Triton-distributed](../../analyses/ByteDance-Seed__Triton-distributed.md)

- Evidence: [docs/primitives.md · wait / consume_token / notify / symm_at](https://github.com/ByteDance-Seed/Triton-distributed/blob/5faca681ba50fd6ac5fc7e99db6b885cdd0add2b/docs/primitives.md), [python/triton_dist/kernels/nvidia/allgather_gemm.py · kernel_consumer_gemm_persistent](https://github.com/ByteDance-Seed/Triton-distributed/blob/5faca681ba50fd6ac5fc7e99db6b885cdd0add2b/python/triton_dist/kernels/nvidia/allgather_gemm.py)
- Use in training: Add a few lines to a Triton GEMM to build an overlapping kernel that waits for per-tile all-gather arrival signals.
- Pitfalls: Token must be bound to the load pointer via consume_token so the compiler does not hoist the load above the wait
- Pitfalls: Must wait on flags for every rank range a tile spans (rank_beg..rank_end)

```
token = dl.wait(ready_ptr + rank_beg, rank_end - rank_beg + 1,
                "gpu", "acquire", waitValue=ready_value)
a_desc = dl.consume_token(a_desc, token)
...
accumulator = tl.dot(a, b.T, accumulator)
```

