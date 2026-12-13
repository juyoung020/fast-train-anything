# For quantized (q4/q8/fp8) KV cache, quantize Q to int8 for integer KQ dot products, online softmax in registers (`quantized-kv-flash-decode`)

- Category: `attention-kernels`
- Bottleneck: `kv-cache-memory`, `memory-bandwidth`
- Repositories: 1

Also known as: For quantized (q4/q8/fp8) KV caches, quantize Q to int8 for integer-dot-product KQ, with online softmax in registers

## Cases

### [ggml-org/llama.cpp](../../analyses/ggml-org__llama.cpp.md)

- Evidence: [ggml/src/ggml-cuda/fattn-vec.cuh · flash_attn_ext_vec (Q_i32, Q_ds, KQ_max, KQ_sum)](https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/ggml/src/ggml-cuda/fattn-vec.cuh)
- Use in training: For long-context evaluation, store KV in low bit width and do integer dot products in the decode kernel without dequantization
- Pitfalls: Thread count (nthreads_KQ) differs per K format — f16 uses 128/cpy_nb, quantized 2-32

```
half2  Q_reg[ncols][(D/2)/nthreads_KQ];
int    Q_i32[ncols][...];
float2  Q_ds[ncols][...];
float KQ_max[ncols]; float KQ_sum[ncols];
```

