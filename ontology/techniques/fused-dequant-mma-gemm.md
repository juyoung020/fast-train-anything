# Dequantize 4-bit weights while loading shared-memory tiles; double-buffered ldmatrix + mma.sync m16n8k16 GEMM (`fused-dequant-mma-gemm`)

- Category: `tensor-cores`
- Bottleneck: `memory-bandwidth`, `memory-roundtrip`, `tensor-core-underuse`
- Repositories: 3

Also known as: A compiler pass that fuses dequantization into the input-load stage of matmul (and the elementwise ops after it) instead of running it as a separate kernel / Dequantize 4-bit weights during shared-memory tile loads; ldmatrix + mma.sync m16n8k16 double-buffered GEMM / Quantized Matmul puzzle - dequantize inside the block right after loading and multiply

## Cases

### [bitsandbytes-foundation/bitsandbytes](../../analyses/bitsandbytes-foundation__bitsandbytes.md)

- Evidence: [csrc/gemm_4bit_sm80.cu · gemm_4bit_sm80_m16n8k16](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/csrc/gemm_4bit_sm80.cu), [csrc/gemm_4bit_sm80.cu · launch_tile](https://github.com/bitsandbytes-foundation/bitsandbytes/blob/43bbf8bdef94f0120dba1a7180fd4baa9e077f04/csrc/gemm_4bit_sm80.cu)
- Use in training: In quantized-base forward passes, unpack only per tile instead of materializing full bf16 weights, cutting bandwidth to 1/4
- Pitfalls: Weights are read once, so ld.global.cs (streaming, avoids cache pollution)
- Pitfalls: Heuristic choosing tile size (MT 32/64/128) from wave count vs SM count, HBM or not, and K/N ratio, calibrated on A10, A100, RTX Pro 6000

```
// +8 padding: 16-byte row alignment, limits bank conflicts to 4-way for both
// K_CHUNK=64 (stride=72, gcd(36,32)=4) and K_CHUNK=128 (stride=136, gcd(68,32)=4).
"ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
"ld.global.cs.v4.u32 {%0,%1,%2,%3},   [%16];\n"
for (int k_iter = 0; k_iter < k_iters; k_iter++) {
    if (k_iter + 1 < k_iters) load_tile(k_iter + 1, next_buf);
    compute(cur_buf);
```

### [mlc-ai/mlc-llm](../../analyses/mlc-ai__mlc-llm.md)

- Evidence: [python/mlc_llm/compiler_pass/fuse_dequantize_matmul_ewise.py · FuseDequantizeMatmulEwise](https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/python/mlc_llm/compiler_pass/fuse_dequantize_matmul_ewise.py), [python/mlc_llm/compiler_pass/pipeline.py · FuseFTDequantizeEpilogue, FuseDequantizeTranspose, FuseDequantizeTake](https://github.com/mlc-ai/mlc-llm/blob/ca6274826acda36fc87c9f40218a8819318ff6bb/python/mlc_llm/compiler_pass/pipeline.py)
- Use in training: In quantized policy inference, attach dequantization to the GEMM load so fp16 weights are not written back to global memory
- Pitfalls: Consumers other than matmul, like embedding take and transpose, need their own passes (FuseDequantizeTake/Transpose)

```
"""A compiler pass that fuses dequantize + matmul + elementwise."""
```

### [srush/Triton-Puzzles](../../analyses/srush__Triton-Puzzles.md)

- Evidence: [Triton-Puzzles.ipynb · Puzzle 12: Quantized Matrix Mult](https://github.com/srush/Triton-Puzzles/blob/4d794abed02292081500ebf4b1e35cd5fc5fb019/Triton-Puzzles.ipynb)
- Use in training: Reduce HBM traffic in low-bit-weight policy inference

