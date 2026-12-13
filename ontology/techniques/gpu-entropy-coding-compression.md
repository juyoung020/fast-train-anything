# Convert KV to quantized symbols and GPU arithmetic-code with per-(layer, channel) CDFs to cut storage and transfer (CacheGen) (`gpu-entropy-coding-compression`)

- Category: `data-pipeline`
- Bottleneck: `memory-capacity`, `network-bandwidth`
- Repositories: 1

Also known as: Convert KV to quantized symbols then GPU arithmetic-code with per-(layer, channel) CDFs to shrink storage and transfer (CacheGen)

## Cases

### [LMCache/LMCache](../../analyses/LMCache__LMCache.md)

- Evidence: [csrc/cuda/ac_enc.cu · encode_kernel](https://github.com/LMCache/LMCache/blob/c8aea156c6f03d316825305415a9ca3926c3e740/csrc/cuda/ac_enc.cu)
- Use in training: When bandwidth bottlenecks sending large tensors (checkpoints, KV) between nodes, shrink them with GPU entropy coding
- Pitfalls: one thread sequentially encodes all tokens of a (layer, channel) — parallelism bound by layers×channels
- Pitfalls: lossy compression (quantization), so quality checks are needed

```
// This is assuming each thread will process all the tokens in the same layer and channel
__global__ void encode_kernel(const uint16_t* cdf, const uint8_t* input_sym, uint8_t* output_buffer, ...)
```

