# K cache as [B,H,Dh/x,L,x] (x = elements per 16 bytes) so each thread does 16B vector loads (`kv-cache-16b-interleaved-layout`)

- Category: `memory-layout`
- Bottleneck: `memory-bandwidth`, `uncoalesced-access`
- Repositories: 1

Also known as: Lay out the K cache as [B,H,Dh/x,L,x] (x = elements per 16 bytes) so each thread does 16B vector loads

## Cases

### [NVIDIA/TensorRT-LLM](../../analyses/NVIDIA__TensorRT-LLM.md)

- Evidence: [cpp/tensorrt_llm/kernels/decoderMaskedMultiheadAttention/mmha_notes.md · k_cache layout](https://github.com/NVIDIA/TensorRT-LLM/blob/3429d018f7e6bd4f2c0935984b2e85dc238a7133/cpp/tensorrt_llm/kernels/decoderMaskedMultiheadAttention/mmha_notes.md)
- Use in training: For kernels reading per-entity state, rearrange axes so one thread reads contiguously in 16B units
- Pitfalls: A simple heuristic sets THREADS_PER_KEY to 256/THREADS_PER_BLOCK (acknowledged by the docs)

```
Layout: `[B, H, Dh/x, L, x]` where `x == QK_ELTS_IN_16B`, i.e., `x == 16` (FP8), `x == 8` (FP16), `x == 4` (FP32)
```

