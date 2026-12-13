# Accumulate attention-backward dQ (and GQA dK/dV) from shared-memory tiles to global in one TMA reduce (atomic add) instead of per-element atomicAdd (`tma-reduce-atomic-grad-accum`)

- Category: `thread-sync-reduction`
- Bottleneck: `lock-contention`, `memory-bandwidth`
- Repositories: 1

Also known as: Accumulate attention-backward dQ (and GQA dK/dV) from shared-memory tiles to global at once with TMA reduction instructions (atomic add) - instead of per-element atomicAdd

## Cases

### [tile-ai/tilelang](../../analyses/tile-ai__tilelang.md)

- Evidence: [examples/flash_attention/example_gqa_bwd_tma_reduce.py · flashattn_bwd_atomic_add](https://github.com/tile-ai/tilelang/blob/b24128c1e862baee0cfc6556d46c814cd16cd9f6/examples/flash_attention/example_gqa_bwd_tma_reduce.py)
- Use in training: When several blocks add to the same output gradient, tile-level asynchronous reduction cuts contention and instruction count
- Pitfalls: The layout may need to change from bshd to bhld for TMA reduction (comment)
- Pitfalls: FP32 atomic add is order-nondeterministic

```
T.atomic_add(dQ[bz, k * block_N : (k + 1) * block_N, bx, :], dq_shared, use_tma=True)
T.atomic_add(dV[bz, by * block_M : (by + 1) * block_M, bx // groups, :], dv_shared, use_tma=True)
```

