# Persistent matmul launching only as many programs as SMs, iterating tiles with stride NUM_SMS + GROUP_M swizzle (`persistent-tile-scheduler`)

- Category: `kernel-structure`
- Bottleneck: `cache-miss`, `gpu-idle`, `launch-overhead`, `load-imbalance`, `tail-latency`
- Repositories: 4

Also known as: A persistent kernel with grid = SM count + a per-SM tile-order table built in advance by the host / A persistent matmul that launches only as many programs as the SM count and loops over tiles at NUM_SMS stride + GROUP_M swizzle / Launch persistent CTAs equal to the SM count and let the tile scheduler assign output tiles cyclically (clusters, raster swizzle) / Static persistent schedule with 128 blocks instead of SM count (148)

## Cases

### [NVIDIA/cutlass](../../analyses/NVIDIA__cutlass.md)

- Evidence: [include/cutlass/gemm/kernel/sm90_tile_scheduler.hpp · get_work_idx_m_and_n (log_swizzle_size, RasterOrder)](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cutlass/gemm/kernel/sm90_tile_scheduler.hpp), [include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_pingpong.hpp · scheduler.fetch_next_work](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cutlass/gemm/kernel/sm90_gemm_tma_warpspecialized_pingpong.hpp)
- Use in training: Process many small jobs (batched GEMM, per-entity kernels) with resident blocks equal to the SM count via a queue to reduce launches and tails
- Pitfalls: A persistent kernel can overlap the previous tile's epilogue with the next tile's load, but if the tile count is not a multiple of the SM count a last-wave tail appears -> Stream-K

```
offset = cluster_id & ((1 << log_swizzle_size) - 1);
extra = cluster_id >> log_swizzle_size;
divmod_cluster_blk_major(cluster_idx_minor_div_swizzle, cluster_idx_major, extra);
cluster_idx_minor = cluster_idx_minor_div_swizzle * (1 << log_swizzle_size) + offset;
```

### [gau-nernst/learn-cuda](../../analyses/gau-nernst__learn-cuda.md)

- Evidence: [02_matmul_sm100/README.md · v7a (small details - 148 blocks) / v7b (128 blocks)](https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/02_matmul_sm100/README.md)
- Effect: claim: 1293 → 1316 TFLOPS; source: 02_matmul_sm100/README.md; conditions: B200 4096^3, reverses at 8192 (1283 → 1239)
- Use in training: For fixed-size training GEMMs, set block count to a divisor of the tile count
- Pitfalls: Make tile count divisible by block count (wave quantization); varies by size

### [pranjalssh/fast.cu](../../analyses/pranjalssh__fast.cu.md)

- Evidence: [h100/matmul/matmul_12.cuh · Schedule<2,...>::next / runKernel12 (kernel<<<NUM_SM,...>>>)](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_12.cuh)
- Use in training: Resident blocks numbering the SM count work through many small tiles and environment bundles from an order table, eliminating tail latency and relaunch cost
- Pitfalls: SPACE_LEN=128 fixed - truncated if there are more than 128 tiles per SM
- Pitfalls: If the shape changes the table and tensor map must be regenerated (the code guards with assert)

```
createHilbert(CEIL_DIV(M, BM*CLUSTER_M), CEIL_DIV(N, BN*CLUSTER_N), NUM_SM/CLUSTER_M/CLUSTER_N, space);
kernel<<<NUM_SM, NUM_THREADS, sMemSize>>>(M, N, K, d_tma_map_C, d_tma_map_A, d_tma_map_B, _dspace);
```

### [thinking-machines-lab/batch_invariant_ops](../../analyses/thinking-machines-lab__batch_invariant_ops.md)

- Evidence: [batch_invariant_ops/batch_invariant_ops.py · _compute_pid / matmul_kernel_persistent](https://github.com/thinking-machines-lab/batch_invariant_ops/blob/f22b1fbe534b1fe045080f44a970a441caaf3c4f/batch_invariant_ops/batch_invariant_ops.py)
- Use in training: Fix tile order for determinism and L2 reuse together.

