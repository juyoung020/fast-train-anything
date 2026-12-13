# Reorder program ids in GROUP_SIZE_M groups (tl.swizzle2d) so consecutive blocks share A row tiles, raising L2 hit rate (`l2-tile-rasterization-swizzle`)

- Category: `cache-blocking`
- Bottleneck: `cache-miss`, `memory-bandwidth`
- Repositories: 12

Also known as: Block swizzle that splits column strips along grid z and flips row direction on even/odd strips (L2 hits) / Change the tile processing order to a Hilbert curve or grouped raster to raise L2 reuse / Mix blockIdx with log_tile bits to rasterize so adjacent CTAs share the same A row tile / Put the PID -> tile mapping's L2 grouping (l2_groupings) and persistent_blocked on the search axes / Raise L2 hit rate with a GROUP_SIZE_M bundled program order (group raster) / Rasterize CTA order in 2D groups (swizzle) to increase L2 reuse / Rearrange GEMM program ids in GROUP_M row-bundle order to raise L2 reuse / Remap program ids in GROUP_SIZE_M group order (tl.swizzle2d) so consecutive blocks share the same A row tile, raising L2 hit rate / Reorder blocks by panel with T.use_swizzle(panel_size=10) for L2 reuse / Swizzle program IDs in GROUP_SIZE_M groups to reuse L2 / Threadblock-order swizzle (swizzle_log) so adjacent blocks share the same A/B tiles for cache reuse / planar_snake traverses output tiles in a snake order (grid_tile_width wide) for L2 reuse

## Cases

### [Bruce-Lee-LY/cuda_hgemm](../../analyses/Bruce-Lee-LY__cuda_hgemm.md)

- Evidence: [src/mma/mma_async_stage3.cu · block_tile_i = (blockIdx.z % 2) ? ((gridDim.y - blockIdx.y - 1) * ...) ; dim3 grid(BLOCK_STRIDE, ...)](https://github.com/Bruce-Lee-LY/cuda_hgemm/blob/0d26c2e4415ab0d0af5a6bfae301275c608d46b4/src/mma/mma_async_stage3.cu)
- Use in training: Group large-GEMM block launch order into strips so concurrently running blocks share the same A rows
- Pitfalls: BLOCK_STRIDE=16 is fixed - needs tuning per GPU and size

```
const size_t block_tile_i =
    (blockIdx.z % 2) ? ((gridDim.y - blockIdx.y - 1) * BLOCK_COL_TILES) : (blockIdx.y * BLOCK_COL_TILES);
dim3 grid(BLOCK_STRIDE, div_ceil(M, BLOCK_ROWS), div_ceil(N, BLOCK_COLS * BLOCK_STRIDE));
```

### [KellerJordan/modded-nanogpt](../../analyses/KellerJordan__modded-nanogpt.md)

- Evidence: [track_1_short/perf/kernels/polar_express.py · _pid_to_block (tl.swizzle2d, GROUP_SIZE_M=8)](https://github.com/KellerJordan/modded-nanogpt/blob/4ea6b937337a4889b8cfe3f38a93d120048d8f71/track_1_short/perf/kernels/polar_express.py)
- Use in training: Hand-written Triton GEMMs should always start with group-ordered tile mapping.

```
pid_m, pid_n = tl.swizzle2d(pid_m, pid_n, num_pid_m, num_pid_n, GROUP_SIZE_M)
```

### [NVIDIA/cutlass](../../analyses/NVIDIA__cutlass.md)

- Evidence: [include/cutlass/gemm/threadblock/threadblock_swizzle.h · GemmIdentityThreadblockSwizzle](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/include/cutlass/gemm/threadblock/threadblock_swizzle.h), [media/docs/cpp/efficient_gemm.md · Threadblock Rasterization](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/media/docs/cpp/efficient_gemm.md)
- Use in training: In large GEMM and attention, change the block-index -> tile mapping so consecutively running blocks share the same input tiles
- Pitfalls: Swizzle width is a tuning target depending on problem shape (log_swizzle_size)

### [jax-ml/jax-triton](../../analyses/jax-ml__jax-triton.md)

- Evidence: [https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/jax/experimental/pallas/ops/gpu/hopper_matmul_mgpu.py · plgpu.planar_snake](https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/jax/experimental/pallas/ops/gpu/hopper_matmul_mgpu.py)
- Use in training: Tile traversal order for persistent GEMM kernels

```
m_cluster_idx, n_cluster_idx = plgpu.planar_snake(
    lin_idx, (m_iters, n_iters), config.grid_minor_dim, config.grid_tile_width)
```

### [microsoft/dion](../../analyses/microsoft__dion.md)

- Evidence: [dion/newton_schulz_triton.py · _pid_to_block](https://github.com/microsoft/dion/blob/7692479288f928a3d61d1cc58137b4dbe4f71000/dion/newton_schulz_triton.py)
- Use in training: In Triton GEMM-family kernels, run blocks that use the same A row tile back to back to raise the L2 hit rate.

```
pid_m, pid_n = tl.swizzle2d(pid_m, pid_n, num_pid_m, num_pid_n, GROUP_SIZE_M)
```

### [mit-han-lab/omniserve](../../analyses/mit-han-lab__omniserve.md)

- Evidence: [kernels/csrc/qgemm/w4a8_per_group/gemm_cuda.cu · get_block_idx_mapping / get_log_tile](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/qgemm/w4a8_per_group/gemm_cuda.cu)
- Use in training: A block order that raises L2 reuse in hand-written large GEMM kernels

```
return make_uint2((blockIdx_x >> log_tile),
                  (blockIdx_y << log_tile) + ((blockIdx_x) & ((1 << (log_tile)) - 1)));
```

### [ml-explore/mlx](../../analyses/ml-explore__mlx.md)

- Evidence: [mlx/backend/metal/matmul.cpp · steel_matmul_regular (swizzle_log)](https://github.com/ml-explore/mlx/blob/245dac1470d9179e0de202fb14455556cbe539b4/mlx/backend/metal/matmul.cpp)
- Use in training: Reorder the large GEMM grid in L2-reuse order
- Pitfalls: No swizzle gain when the row tile count is small (tm<=3)

```
// TODO: Explore device-based tuning for swizzle
int swizzle_log = tm <= 3 ? 0 : 1;
if (devc == 's' || devc == 'c') swizzle_log = 2;
else if (devc == 'd') swizzle_log = (M > N) ? 0 : 2;
int tile = 1 << swizzle_log;
tn = tn * tile;
```

### [pranjalssh/fast.cu](../../analyses/pranjalssh__fast.cu.md)

- Evidence: [h100/matmul/matmul_12.cuh · rot / createHilbert](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/h100/matmul/matmul_12.cuh), [gb300/nvfp4/README.md · Schedulers: raster pocket-8x4 hilbert owned-* auto](https://github.com/pranjalssh/fast.cu/blob/2dfe5e26aecfd9e5f27bf9d5837deea01acda24b/gb300/nvfp4/README.md)
- Use in training: In large GEMM and stencils, order blocks so concurrently running blocks share the same A row and B column
- Pitfalls: The siboehm blog reports no effect if the L2 hit rate is already ~80% - adopt after measuring

### [pytorch/helion](../../analyses/pytorch__helion.md)

- Evidence: [README.md · l2_groupings / pid_type](https://github.com/pytorch/helion/blob/17a8d6d2ddd6f2b34f2a4e3b7de4f5734609cad1/README.md)
- Use in training: Tile-order grouping for L2 reuse in matmul-type kernels

### [pytorch/pytorch](../../analyses/pytorch__pytorch.md)

- Evidence: [torch/_inductor/kernel/templates/triton_mm.py.jinja · re-order program ID for better L2 performance](https://github.com/pytorch/pytorch/blob/b78a024aa67e23c629197d2981bc4aa0121da583/torch/_inductor/kernel/templates/triton_mm.py.jinja)
- Use in training: Include by default when hand-writing large-batch policy and value-network GEMM in Triton
- Pitfalls: tl.max_contiguous/tl.multiple_of hints are attached only when strides are contiguous (wrong hints give wrong vector loads)

```
width = GROUP_M * grid_n
group_id = pid // width
group_size = min(grid_m - group_id * GROUP_M, GROUP_M)
pid_m = group_id * GROUP_M + (pid % group_size)
pid_n = (pid % width) // (group_size)
```

### [tile-ai/tilelang](../../analyses/tile-ai__tilelang.md)

- Evidence: [examples/gemm/example_gemm_advanced_autotune.py · T.use_swizzle](https://github.com/tile-ai/tilelang/blob/b24128c1e862baee0cfc6556d46c814cd16cd9f6/examples/gemm/example_gemm_advanced_autotune.py)
- Use in training: Raise the L2 hit rate in large GEMMs

```
T.use_swizzle(panel_size=10, enable=enable_rasteration)
```

### [triton-lang/triton](../../analyses/triton-lang__triton.md)

- Evidence: [python/tutorials/03-matrix-multiplication.py · matmul_kernel (group_id, first_pid_m)](https://github.com/triton-lang/triton/blob/04c0c16f55253485b3f3575e642e73387a9f6d73/python/tutorials/03-matrix-multiplication.py)
- Use in training: Put group raster into training GEMMs and fused kernels written in Triton for L2 reuse
- Pitfalls: The last group may be small (min handling is mandatory)

```
num_pid_in_group = GROUP_SIZE_M * num_pid_n
group_id = pid // num_pid_in_group
first_pid_m = group_id * GROUP_SIZE_M
group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
pid_n = (pid % num_pid_in_group) // group_size_m
```

