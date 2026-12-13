# ldmatrix.x4 (four 8x8 b16 tiles) -> mma.m16n8k16, 32-bit smem addresses via cvta (`tensor-core-mma-fragments`)

- Category: `tensor-cores`
- Bottleneck: `instruction-throughput`, `tensor-core-underuse`
- Repositories: 5

Also known as: Effect of adopting tensor cores step by step WMMA → WGMMA → tcgen05 (educational kernels) / Load fragments from shared memory to registers with ldmatrix (LDSM), then mma.sync (16x8x16) / Put warp tiles on tensor cores with WMMA fragments / ldmatrix.x4 (four 8x8 b16 tiles) → mma.m16n8k16, 32-bit smem address via cvta / ldmatrix.x4 for smem->register fragments, issue mma.sync.m16n8k16 directly

## Cases

### [Bruce-Lee-LY/cuda_hgemm](../../analyses/Bruce-Lee-LY__cuda_hgemm.md)

- Evidence: [src/common/ptx.h · LDMATRIX_X4 / HMMA16816](https://github.com/Bruce-Lee-LY/cuda_hgemm/blob/0d26c2e4415ab0d0af5a6bfae301275c608d46b4/src/common/ptx.h)
- Use in training: Control fragment layout directly (vs WMMA) to enable register reuse and double buffering
- Pitfalls: f16 accumulation loses precision at large K - use f32 accumulation (.f32.f16.f16.f32) for training

```
asm volatile("ldmatrix.sync.aligned.x4.m8n8.shared.b16 {%0, %1, %2, %3}, [%4];\n" ...);
asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0, %1}, {%2, %3, %4, %5}, {%6, %7}, {%8, %9};\n" ...);
```

### [HazyResearch/ThunderKittens](../../analyses/HazyResearch__ThunderKittens.md)

- Evidence: [kernels/gemm/educational_b200/README.md · Level 04~06](https://github.com/HazyResearch/ThunderKittens/blob/67845f5fa48d05343dbbc1ba1403f11061f08d2d/kernels/gemm/educational_b200/README.md)
- Effect: claim: CUDA cores 11 → WMMA 26 → TMA+WMMA 55 → tcgen05+TMA 293 TFLOPs; source: kernels/gemm/educational_b200/README.md; conditions: B200 4096^3
- Use in training: Using the MMA instructions matching the tensor core generation is the single biggest win
- Pitfalls: a naive BF16 loop on CUDA cores is slower than an FP32 loop due to FP32 conversions (Level 01 vs 02 comment)

### [NVIDIA/cutlass](../../analyses/NVIDIA__cutlass.md)

- Evidence: [examples/cute/tutorial/sgemm_sm80.cu · SM75_U32x4_LDSM_N / SM80_16x8x16_F16F16F16F16_TN](https://github.com/NVIDIA/cutlass/blob/4c307811cae344367ea98073ae871383bc20cc75/examples/cute/tutorial/sgemm_sm80.cu)
- Use in training: Ampere/Ada (RTX 30/40) have no wgmma, so cp.async + ldmatrix + mma.sync is the best tensor-core path
- Pitfalls: The thread-element mapping of ldmatrix must match the mma fragment layout (CuTe computes it automatically)

```
TiledCopy copyA = make_tiled_copy(Copy_Atom<SM80_CP_ASYNC_CACHEALWAYS<uint128_t>, half_t>{}, ...);
TiledMMA mmaC = make_tiled_mma(SM80_16x8x16_F16F16F16F16_TN{}, ...);
Copy_Atom<SM75_U32x4_LDSM_N, half_t> s2r_atom_A;
```

### [gau-nernst/learn-cuda](../../analyses/gau-nernst__learn-cuda.md)

- Evidence: [02_matmul_sm80/README.md · Lessons learned: ldmatrix / mma / cvta](https://github.com/gau-nernst/learn-cuda/blob/afcb20b1bd89065c31a1575c276aba686fc4dfce/02_matmul_sm80/README.md)
- Use in training: Minimal building block for hand-written tensor core kernels on Ampere and later
- Pitfalls: PTX expects 32-bit smem addresses — convert generic pointers with cvta
- Pitfalls: ldmatrix has bank conflicts with a plain row layout

### [leimao/CUDA-GEMM-Optimization](../../analyses/leimao__CUDA-GEMM-Optimization.md)

- Evidence: [src/07_2d_block_tiling_2d_warp_tiling_2d_thread_tiling_matrix_transpose_wmma_vectorized_memory_access.cu · nvcuda::wmma::mma_sync](https://github.com/leimao/CUDA-GEMM-Optimization/blob/747e49b418bca18557581969c78333443055fd43/src/07_2d_block_tiling_2d_warp_tiling_2d_thread_tiling_matrix_transpose_wmma_vectorized_memory_access.cu)
- Effect: claim: FP16 V06 vec 28.5 → V07 vec 55.0 TFLOPS; source: README.md; conditions: RTX 3090
- Use in training: Minimal step to convert SIMT kernels to WMMA for FP16/BF16 policy-net training
- Pitfalls: 40% of cuBLAS 139 TFLOPS — tensor cores starve without smem feeding (cp.async, swizzle, multistage pipeline)

