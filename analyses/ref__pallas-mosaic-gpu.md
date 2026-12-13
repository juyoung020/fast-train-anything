# Reference document: Pallas (Mosaic GPU / TPU) pipelining and matmul guide

Source (jax commit `dc95f7f19a5a3d8d1e032f4628a35fa15ac13439`):
- https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/docs/pallas/gpu/pipelining.md
- https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/docs/pallas/tpu/matmul.md
- https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/jax/experimental/pallas/ops/gpu/hopper_matmul_mgpu.py

## Key points
- **emit_pipeline**: overlaps GMEM↔SMEM asynchronous copies with tensor-core compute. `max_concurrent_steps` 2 saves SMEM to raise occupancy (ALU-centric kernels), and 4~6 raises memory utilization. Autotuning is recommended.
- **delay_release**: delays buffer reuse by N iterations. Used together with `wgmma_wait(1)` so that one WGMMA is always in flight (the tensor-core pipeline is never drained). Forgetting it causes a silent data race.
- **wgmma operand formats**: `TilingTransform((8, swizzle_elems))` + `SwizzleTransform(swizzle)`, `find_swizzle(tile_k*bytes*8)`.
- **plgpu.ACC**: a register-resident accumulator. In warp specialization it must be created only inside the compute thread's `compute_context` so the memory thread's registers are not wasted.
- **memory_registers=40**: memory-thread registers; the rest are divided equally among compute threads. Adjust if you see spills.
- **Hopper matmul example**: two compute warpgroups split the RHS columns, the cluster dimension M/N is chosen (TMA multicast), `planar_snake` tile traversal, and the epilogue stores epi_tile 64×64 pieces by TMA alternating between two SMEM slots.
- **TPU matmul**: bf16 input + an f32 VMEM accumulator (scratch), downcast only at the last K step. On v5e, 197 TFLOP/s and 819 GB/s → more than about 240 FLOP/byte is needed to be compute bound. 512×1024×1024 raises utilization greatly compared with a 128³ block (the document's wording: 80~90% on large matrices). Fused activations hardly affect utilization.

## Connected techniques (record: jax-ml__jax-triton.yaml)
multistage-async-copy-pipeline, wgmma-async-warpgroup-mma, warp-specialized-pingpong, warpgroup-register-reallocation, l2-tile-rasterization-swizzle, epilogue-pipelining
