# E8-lattice (+1/4 shift) 8-dim vector codebook: store 256 magnitudes, recover 7 sign bits and parity by bit ops (2^16 codes in a 1 KB table) (`lattice-vector-codebook`)

- Category: `quantization`
- Bottleneck: `cache-miss`, `memory-bandwidth`
- Repositories: 1

Also known as: E8 lattice (+1/4 shift) 8-dim vector codebook - stores only 256 absolute values; 7 sign bits and parity restored via bit ops (2^16 codes in a 1KB table)

## Cases

### [Cornell-RelaxML/quip-sharp](../../analyses/Cornell-RelaxML__quip-sharp.md)

- Evidence: [lib/codebook/latticee8_padded12.py · get_full_grid / E8P12_codebook](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/lib/codebook/latticee8_padded12.py), [quiptools/quiptools_e8p_gemv.cu · mask_lop3 / add_as_half2](https://github.com/Cornell-RelaxML/quip-sharp/blob/1d8f873e9a2a8b86b12bb1064c312c5689b77d98/quiptools/quiptools_e8p_gemv.cu)
- Effect: claim: 2-bit 7B decode 176 tok/s (FP16 57.7); source: README.md; conditions: RTX 6000 Ada
- Use in training: For extreme low-bit (2-bit) compression, high-dimensional lattice vector quantization has lower error than scalar quantization at the same bits
- Pitfalls: Codebook table must be small enough for L1/constant cache - large codebooks (AQLM 2^16 entries) decode slowly
- Pitfalls: Hessian computation accumulates in FP64 (README) - slow on GPUs with weak FP64

```
s = b; s = s ^ (s >> 4); s = s ^ (s >> 8); s = s ^ (s >> 16);   // sign parity
uint32_t x = codebook_abs[(a >> 0) & 255];
x = x ^ ((s & 0x11111111) * 14);                                  // sign flip
uint32_t w00 = add_as_half2(mask_lop3(x << 4, XMASK, WMASK), o);  // nibble -> half2
```

