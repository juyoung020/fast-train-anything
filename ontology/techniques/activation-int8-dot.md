# Quantize activations on the fly to int8 per 32-element block (q8_1 = scale d and d*sum), then integer dot with quantized weights (dp4a, int8 MMA, vdotq) (`activation-int8-dot`)

- Category: `quantization`
- Bottleneck: `instruction-throughput`, `memory-bandwidth`
- Repositories: 1

Also known as: Quantize activations to int8 on the fly per block of 32 (q8_1 = scale d and d*sum), then integer dot product with quantized weights (dp4a, int8 MMA, vdotq)

## Cases

### [ggml-org/llama.cpp](../../analyses/ggml-org__llama.cpp.md)

- Evidence: [ggml/src/ggml-cuda/quantize.cu · quantize_q8_1](https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/ggml/src/ggml-cuda/quantize.cu), [ggml/src/ggml-cuda/vecdotq.cuh · vec_dot_q4_0_q8_1_impl](https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/ggml/src/ggml-cuda/vecdotq.cuh), [ggml/src/ggml-cpu/arch/arm/quants.c · ggml_vec_dot_q4_0_q8_0](https://github.com/ggml-org/llama.cpp/blob/2ce91a907516f72be176f3bd9eb39a578b033060/ggml/src/ggml-cpu/arch/arm/quants.c)
- Use in training: When rolling out quantized policies on CPU/edge, convert activations to int8 too and compute with integer dot products instead of dequantizing
- Pitfalls: Adds activation quantization error — keep conditions for falling back to the fp16 path (cuBLAS)
- Pitfalls: Extracting two nibbles with a 0x0F0F0F0F mask puts four int8 values in one register, multiplied in a single dp4a

```
const int vi0 = (v[i] >> 0) & 0x0F0F0F0F;
const int vi1 = (v[i] >> 4) & 0x0F0F0F0F;
sumi = ggml_cuda_dp4a(vi0, u[2*i+0], sumi);
sumi = ggml_cuda_dp4a(vi1, u[2*i+1], sumi);
...
// second part effectively subtracts 8 from each quant value
return d4 * (sumi * ds8f.x - (8*vdr/QI4_0) * ds8f.y);
```

