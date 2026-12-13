# Get occupancy via wp.get_suggested_block_size and set per-world constraint-row threads for 6 waves, warp-multiple (`occupancy-sized-threads-per-world`)

- Category: `registers-occupancy`
- Bottleneck: `load-imbalance`, `low-occupancy`
- Repositories: 1

Also known as: Get occupancy via wp.get_suggested_block_size and set threads per world for constraint rows targeting 6 waves, in warp multiples

## Cases

### [google-deepmind/mujoco_warp](../../analyses/google-deepmind__mujoco_warp.md)

- Evidence: [mujoco_warp/_src/warp_util.py · efc_threads_per_world](https://github.com/google-deepmind/mujoco_warp/blob/1dff72d5c6cf2b927816af6889bbc854f6c48eb9/mujoco_warp/_src/warp_util.py)
- Use in training: With few worlds, more threads per world to fill the GPU; fewer threads when worlds are many

```
block_size, min_grid_size = wp.get_suggested_block_size(kernel, device)
# Iterative updates need extra waves as converged worlds stop contributing work.
warps = max(1, num_waves * block_size * min_grid_size // (32 * max(1, nworld)))
return 32 * min(njmax // 32, warps)
```

