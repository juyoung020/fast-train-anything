# Pack ternary weights four 2-bit per byte, then shift and mask (`ternary-2bit-int8-dot-simd`)

- Category: `simd-intrinsics`
- Bottleneck: `instruction-throughput`, `memory-bandwidth`
- Repositories: 1

Also known as: Pack ternary weights 4 per byte at 2 bits -> unpack with shift and mask (0x03), multiply with INT8 activations via _mm256_maddubs_epi16 (NEON vdotq_s32), accumulate INT16 32 times and then widen to INT32 with madd

## Cases

### [microsoft/BitNet](../../analyses/microsoft__BitNet.md)

- Evidence: [src/ggml-bitnet-mad.cpp · ggml_vec_dot_i2_i8_s (AVX2 / ARM_FEATURE_DOTPROD paths)](https://github.com/microsoft/BitNet/blob/0b341e582afbf9e1011f24744b554c96a3477eb5/src/ggml-bitnet-mad.cpp)
- Effect: claim: x86 2.37-6.17x, ARM 1.37-5.07x; source: README.md; conditions: vs full-precision llama.cpp
- Use in training: Low-bit policy GEMV on CPU rollout workers with 4-8x memory-bandwidth reduction + integer SIMD
- Pitfalls: Weights are stored as {0,1,2} (unsigned) to meet maddubs' u8 x s8 requirement, with the offset (-1) corrected separately by the activation sum (inferred)
- Pitfalls: INT16 accumulation must widen to INT32 every 32 blocks because of the overflow limit
- Pitfalls: QK_I2_S block size differs: 128 on x86, 64 on ARM

```
__m256i xq8_3 = _mm256_loadu_si256((const __m256i*)(px));
__m256i xq8_2 = _mm256_srli_epi16(xq8_3, 2);  ... xq8_0 = _mm256_srli_epi16(xq8_3, 6);
xq8_3 = _mm256_and_si256(xq8_3, mask);         // mask = 0x03
xq8_0 = _mm256_maddubs_epi16(xq8_0, yq8_0);    // u8(0..2) x s8 -> s16 pair sums
accu32 = _mm256_add_epi16(accu32, _mm256_add_epi16(xq8_0, xq8_1));
accu = _mm256_add_epi32(_mm256_madd_epi16(accu32, one16), accu);   // to INT32 every 32 times
```

