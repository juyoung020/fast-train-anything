# Add warps without growing the output tile: warps split the same tile along k and reduce in shared memory with a log tree (`k-split-intra-block-reduce`)

- Category: `registers-occupancy`
- Bottleneck: `low-occupancy`, `register-pressure`
- Repositories: 1

Also known as: To add warps without growing the output tile, several warps split the same output tile along k then do a shared-memory log reduction

## Cases

### [IST-DASLab/marlin](../../analyses/IST-DASLab__marlin.md)

- Evidence: [marlin/marlin_cuda_kernel.cu · thread_block_reduce](https://github.com/IST-DASLab/marlin/blob/1f25790bdd49fba53106164a24666dade68d7c90/marlin/marlin_cuda_kernel.cu)
- Use in training: When small batches give no m-direction parallelism, get latency-hiding warps via k-splitting

```
// Parallel logarithmic shared memory reduction. We make sure to avoid any unnecessary read or write iterations,
// e.g., for two warps we write only once by warp 1 and read only once by warp 0.
// 8 warps are a good choice since every SM has 4 schedulers ...
```

