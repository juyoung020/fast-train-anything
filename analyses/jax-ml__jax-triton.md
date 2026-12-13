# jax-ml/jax-triton — calling Triton kernels from JAX

Commit `7ce90968589e0a6ff0ce1dfe6a760299704cf262`. Pallas GPU tips are linked to the jax repository documents and examples as URL evidence (`ref__pallas-mosaic-gpu.md`).

## Techniques
1. **Run-time autotuning inside a user-defined call** (`runtime-autotune-in-custom-call`): `triton_lib.py`: kernels per configuration are bundled into one `TritonAutotunedKernelCall` and chosen on the first run. Aliased buffers are passed with their size and restored during measurement. Configurations that conflict with the user's metaparams are removed at lowering time.
2. **XLA FFI zero-copy connection** (`zero-copy-framework-interop`): `ffi_lowering(..., operand_output_aliases=...)`, and `cost_estimate_json` passes cost to the scheduler.
3~7. Pallas Mosaic GPU (reference documents): multiple buffers (`multistage-async-copy-pipeline`), keeping 1 WGMMA in flight (`wgmma-async-warpgroup-mma`), warp specialization (`warp-specialized-pingpong`), 40 registers for the memory thread (`warpgroup-register-reallocation`), serpentine traversal (`l2-tile-rasterization-swizzle`), double-buffered epilogue TMA store (`epilogue-pipelining`).

## Anti-patterns
- When tuning in-place update kernels, results are corrupted without alias restoration.
- Missing delay_release → a silent data race.

## Sources
- https://github.com/jax-ml/jax-triton/blob/7ce90968589e0a6ff0ce1dfe6a760299704cf262/jax_triton/triton_lib.py
- https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/jax/experimental/pallas/ops/gpu/hopper_matmul_mgpu.py
- https://github.com/jax-ml/jax/blob/dc95f7f19a5a3d8d1e032f4628a35fa15ac13439/docs/pallas/gpu/pipelining.md
