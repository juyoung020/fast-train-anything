# Flip float sign bits into order-preserving uint keys and pack (depth/index) into one uint64 for argmax in a single atomic_max (`float-flip-atomic-max`)

- Category: `thread-sync-reduction`
- Bottleneck: `instruction-throughput`, `lock-contention`
- Repositories: 1

Also known as: Turn float bits into an order-preserving uint key by sign flipping, pack (depth|index) into one uint64 and argmax with a single atomic_max, using the atomic only after a comparison

## Cases

### [newton-physics/newton](../../analyses/newton-physics__newton.md)

- Evidence: [newton/_src/geometry/contact_reduction.py · float_flip / float_unflip](https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/newton/_src/geometry/contact_reduction.py), [newton/_src/geometry/contact_reduction_global.py · reduction_update_slot](https://github.com/newton-physics/newton/blob/97fed3200ac90944a790de47b5daa90cb8c784bc/newton/_src/geometry/contact_reduction_global.py)
- Use in training: A standard technique on GPU to pick the 'element with the maximum' with one atomic and no lock
- Pitfalls: A non-atomic pre-read then compare may be stale, but atomic_max guarantees final correctness

```
uint32_t mask = (uint32_t)(-(int)(i >> 31)) | 0x80000000;  return i ^ mask;
if values[value_idx] < value:          # Check before atomic to reduce contention
    wp.atomic_max(values, value_idx, value)
```

