# Serialize programs adding into the same gradient row with per-D-segment spinlocks (n_locks), optional Kahan summation (`spinlock-blocked-accumulate`)

- Category: `thread-sync-reduction`
- Bottleneck: `lock-contention`, `numerical-drift`
- Repositories: 1

Also known as: Serialize multiple programs adding to the same gradient row with per-D-range spinlocks (n_locks), optional Kahan summation

## Cases

### [apple-aiml-research/ml-cross-entropy](../../analyses/apple-aiml-research__ml-cross-entropy.md)

- Evidence: [cut_cross_entropy/cce_backward.py · _mm_backward (lock_offset, tl_lock_add / tl_lock_kahan_sum)](https://github.com/apple-aiml-research/ml-cross-entropy/blob/3de376c106a1916bc5e1b619f9c77c87a461ee1c/cut_cross_entropy/cce_backward.py), [cut_cross_entropy/tl_utils.py · tl_lock_add](https://github.com/apple-aiml-research/ml-cross-entropy/blob/3de376c106a1916bc5e1b619f9c77c87a461ee1c/cut_cross_entropy/tl_utils.py)
- Use in training: Use block-level locks + plain load/store instead of elementwise atomic_add to enable bf16 accumulation and compensated sums
- Pitfalls: Multiple locks per D range split contention; a single lock would serialize
- Pitfalls: bf16 accumulation loses precision on long sequences -> Kahan (compensated sum) or fp32 temp buffer

```
lock_offset = d // tl.cdiv(D, BLOCK_D * n_locks)
while tl.atomic_cas(lock_ptr, 0, 1) == 1:
    pass
cur_v = tl.load(ptrs, mask=mask, other=0.0, eviction_policy="evict_last")
tl.store(ptrs, v + cur_v, mask=mask, eviction_policy="evict_last")
tl.atomic_xchg(lock_ptr, 0)
```

