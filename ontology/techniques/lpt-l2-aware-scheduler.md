# Assign causal attention tiles longest-processing-time first, swizzled in regions whose K and V fit in L2 (32 MB) (`lpt-l2-aware-scheduler`)

- Category: `scheduling-batching`
- Bottleneck: `cache-miss`, `load-imbalance`
- Repositories: 1

Also known as: Assign causal attention tiles longest-processing-time first (LPT), swizzled in regions where K/V fit in L2 (32MB)

## Cases

### [Dao-AILab/flash-attention](../../analyses/Dao-AILab__flash-attention.md)

- Evidence: [hopper/tile_scheduler.hpp · DynamicPersistentTileScheduler (size_l2, swizzle)](https://github.com/Dao-AILab/flash-attention/blob/b4a674a0405241d66756abe10d9e1f455145ae8c/hopper/tile_scheduler.hpp)
- Use in training: Assign tiles of differing work (causal masks, variable-length episodes) to persistent blocks longest first
- Pitfalls: Power-of-2 swizzle regions are faster (comment); remainder heads handled separately

```
// longest-processing-time-first scheduling: the longest remaining tile is assigned to the first SM that's free.
int const size_l2 = 32 * 1024 * 1024;  // 32 MB for K & V
int const swizzle = (size_l2 < size_one_kv_head ? 1 : (1 << find_log2_floor(size_l2 / size_one_kv_head))) * ...;
```

