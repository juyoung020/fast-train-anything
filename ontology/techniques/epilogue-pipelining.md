# Split the accumulator into epi_tile pieces, alternate between 2 SMEM slots, store to GMEM asynchronously via TMA (`epilogue-pipelining`)

- Category: `async-pipelining`
- Bottleneck: `gpu-idle`, `latency-bound`, `memory-bandwidth`, `tensor-core-underuse`
- Repositories: 2

Also known as: Pipeline the epilogue (TMEM→registers→smem→TMA store) with the next tile's main loop / Split the accumulator into epi_tile pieces alternating between 2 SMEM slots, async-store to GMEM via TMA, waiting only for the previous slot store (wait_smem_to_gmem(1))

## Cases

### [HazyResearch/ThunderKittens](../../analyses/HazyResearch__ThunderKittens.md)

- Evidence: [kernels/gemm/educational_b200/level_08.cu · Level 08 epilogue pipelining](https://github.com/HazyResearch/ThunderKittens/blob/67845f5fa48d05343dbbc1ba1403f11061f08d2d/kernels/gemm/educational_b200/level_08.cu)
- Effect: claim: 731 → 1050 TFLOPs; source: kernels/gemm/educational_b200/README.md; conditions: B200 4096^3, Level 07→08
- Use in training: Hide result writes (postprocessing) behind the next compute to remove tensor core idle

### [jax-ml/jax-triton](../../analyses/jax-ml__jax-triton.md)

- Evidence: [https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/jax/experimental/pallas/ops/gpu/hopper_matmul_mgpu.py · compute_context._acc_scope](https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/jax/experimental/pallas/ops/gpu/hopper_matmul_mgpu.py)
- Use in training: In kernels with large outputs (GEMM·attention), overlap epilogue stores with transforming the next piece
- Pitfalls: Output SMEM swizzle (find_swizzle) must match the tiling transform for bank-conflict-free TMA stores

```
slot = (epi_mi * (tile_n // epi_tile_n) + epi_ni) % 2
plgpu.wait_smem_to_gmem(1, wait_read_only=True)
out_smem[wg_idx, slot] = acc[epi_m_slice, epi_n_slice]
plgpu.commit_smem()
plgpu.copy_smem_to_gmem(out_smem.at[wg_idx, slot], out_gmem.at[...])
```

