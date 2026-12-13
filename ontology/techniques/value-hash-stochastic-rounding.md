# Generate stochastic-rounding noise by multiply/xorshift hashing bits of 4 values + position instead of stateful RNG: deterministic and stateless (`value-hash-stochastic-rounding`)

- Category: `low-precision-training`
- Bottleneck: `memory-bandwidth`, `numerical-drift`
- Repositories: 1

Also known as: Generate stochastic-rounding random numbers by multiply/xorshift hashing the bits and positions of 4 values instead of a stateful RNG; deterministic and stateless

## Cases

### [deepseek-ai/TileKernels](../../analyses/deepseek-ai__TileKernels.md)

- Evidence: [tile_kernels/quant/stochastic_rounding.py · rbits_hash_cuda](https://github.com/deepseek-ai/TileKernels/blob/370fc7fcc09a6f7ea04679ee65c9a9f3b50f4a18/tile_kernels/quant/stochastic_rounding.py)
- Use in training: Stochastic rounding for low-precision weight/optimizer updates without RNG state memory.
- Pitfalls: Same value and same position give the same random number; reproducible but may introduce correlation.

```
h += T.reinterpret(values[0], T.uint32) * _MAGIC[0]
...
h = h ^ (h >> 23); h = h * _MAGIC_A; h = h ^ (h >> 16)
res[0] = h * _MAGIC_B; res[0] = res[0] ^ (res[0] >> 11)
```

