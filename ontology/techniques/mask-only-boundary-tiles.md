# Apply causal mask only to diagonal blocks (separate STAGE); off-diagonal blocks take the maskless fast path (`mask-only-boundary-tiles`)

- Category: `divergence`
- Bottleneck: `branch-divergence`, `instruction-throughput`
- Repositories: 2

Also known as: Apply the causal mask only to diagonal blocks (STAGE separation) - off-diagonal blocks take a fast path with no mask / Run masked iterations only for blocks needing causal/local masks; the rest use unmasked iterations

## Cases

### [Dao-AILab/flash-attention](../../analyses/Dao-AILab__flash-attention.md)

- Evidence: [hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp · n_block_min_causal_local_mask loop split](https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/hopper/mainloop_fwd_sm90_tma_gmma_ws.hpp)
- Use in training: Send only boundary tiles down the masked path

```
for (; n_block >= n_block_min_causal_local_mask; --n_block) { fwd_step(n_block, mask_fn, true_type{}); }
// later blocks without mask/inf checks
```

### [triton-lang/triton](../../analyses/triton-lang__triton.md)

- Evidence: [python/tutorials/06-fused-attention.py · _attn_fwd (STAGE & 1 / STAGE & 2)](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/tutorials/06-fused-attention.py)
- Use in training: Even for batch kernels with padding and termination masks, separate only the boundary blocks into the mask path
- Pitfalls: Assumes BLOCK_M >= BLOCK_N for diagonal-block handling (keep filter)

```
if STAGE == 1:   lo, hi = 0, start_m * BLOCK_M                 # fully lower block - no mask
elif STAGE == 2: lo, hi = start_m * BLOCK_M, (start_m + 1) * BLOCK_M   # diagonal block only - tl.where mask
```

