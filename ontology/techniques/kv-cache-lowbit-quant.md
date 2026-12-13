# KV4: SmoothAttention (scales moving key channel outliers to the query side) reduces 4-bit KV error (`kv-cache-lowbit-quant`)

- Category: `kv-cache`
- Bottleneck: `kv-cache-memory`, `memory-bandwidth`
- Repositories: 5

Also known as: KV4 - SmoothAttention (a scale that moves key channel outliers to the query side) mitigates 4-bit KV error, dequantized in the attention kernel to be memory-bandwidth-bound / On KV write, compute warp min/max stats per head and token for asymmetric int8/int4 quantization (optional integer-rounded zero point); dequantize with PRMT on read / Quantize the KV cache (after a Hadamard rotation) to asymmetric INT4, store in the paged cache, and dequantize inside the decode kernel / Rotate KV by Hadamard per 32-element group (H4 in registers + H8 by warp shuffle) then quantize to 2-8 bits, packed in bit planes / Store KV cache in int8/low-bit (TQ3/TQ4) to save memory and bandwidth, selected by a mode bitfield

## Cases

### [InternLM/lmdeploy](../../analyses/InternLM__lmdeploy.md)

- Evidence: [src/turbomind/kernels/attention/quantization.h · warp_stats, quantize](https://github.com/InternLM/lmdeploy/blob/3ce1cb114fb24ba0c591fc8264f6d3e66c50f3f2/src/turbomind/kernels/attention/quantization.h)
- Use in training: Store rollout KV in low bit to raise concurrent sample count (online method needing no calibration data)
- Pitfalls: rintf (cvt.rni) and roundf (cvt.rzi(x+0.5)) round differently, so match them for bitwise comparison with the reference (TM_ROUND_USE_CVT_RNI)

```
const float inv_q_max = fdividef(1.f, float((1 << n_bits) - 1));
const float scale     = ((float)stats[1] - (float)stats[0]) * inv_q_max;
param[s][0]           = (P)scale;
param[s][1]           = (P)stats[0];
if constexpr (kForceIntZeroPoint) {
    param[s][1] = (P)(rintf((float)stats[0] / scale) * scale);
```

### [alibaba/MNN](../../analyses/alibaba__MNN.md)

- Evidence: [docs/transformers/llm.md · attention_mode](https://github.com/alibaba/MNN/blob/052fca7c26dc63138d83aabf77a94a99e4f4f4ae/docs/transformers/llm.md)
- Effect: claim: KV-INT8 can make short-context prefill 5-14% slower (Metal); source: docs/transformers/llm.md; conditions: Metal backend, quantized KV excluded from fused prefill
- Use in training: Store KV in int8 for transformer policy inference over long rollouts
- Pitfalls: Enabling quantized KV disables the Metal fused flash-attention path

```
attention_mode = flash_attention * 8 + kv_quant_mode   // default 8
0=不量化 1=Key int8 2=KV int8 3=Key TQ3 4=KV TQ3 5=Key TQ4 6=KV TQ4
```

### [mit-han-lab/omniserve](../../analyses/mit-han-lab__omniserve.md)

- Evidence: [kernels/csrc/fused_attention/fused_attention_per_tensor/dense_attention/decoderMaskedMultiheadAttention.cu · decoderMaskedMultiheadAttention](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/kernels/csrc/fused_attention/fused_attention_per_tensor/dense_attention/decoderMaskedMultiheadAttention.cu), [README.md · SmoothAttention](https://github.com/mit-han-lab/omniserve/blob/02b2925aa6fa3b92b06316a1524b7f38922cd9c8/README.md)
- Use in training: Cut KV memory of long-context policy inference to 1/4

### [spcl/QuaRot](../../analyses/spcl__QuaRot.md)

- Evidence: [quarot/transformers/kv_cache.py · MultiLayerPagedKVCache4Bit / asym_quantize_and_pack_i4](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/transformers/kv_cache.py), [quarot/kernels/flashinfer.cu · batch_decode_i4](https://github.com/spcl/QuaRot/blob/5008669b08c1f11f9b64d52d16fddd47ca754c5a/quarot/kernels/flashinfer.cu)
- Use in training: Reduce rollout inference memory of long-context policies (transformer policies)
- Pitfalls: If K is rotated, the same rotation must be applied to q so the dot product is preserved

```
head_dim if disable_quant else head_dim // 2,
dtype=torch.float16 if disable_quant else torch.uint8
q = matmul_had_cuda(q, dtype=self.hadamard_dtype)   # q gets the same rotation so the dot product is invariant
```

### [turboderp-org/exllamav3](../../analyses/turboderp-org__exllamav3.md)

- Evidence: [exllamav3/exllamav3_ext/cache/q_cache_kernels.cuh · had_4_inreg, had_8_subgroup](https://github.com/turboderp-org/exllamav3/blob/896a4f1213ce48138cc5837a6417d41cf5d4bf33/exllamav3/exllamav3_ext/cache/q_cache_kernels.cuh)
- Use in training: Store KV and replay state of long rollouts as low-bit after rotation - the rotation uses only registers and shuffles
- Pitfalls: A comment says the midpoint grid ((2q+1)/2^bits - 1) has about 5% lower MSE than the rounding grid
- Pitfalls: Widths that are not powers of 2, such as 5 bits, are split into 4-bit + 1-bit planes so they do not cross word boundaries

```
had_4_inreg(v0, v1, v2, v3);
had_8_subgroup(v0, v1, v2, v3, lane);
constexpr float r32 = 0.17677669529663688110f;  // 1/sqrt(32)
```

