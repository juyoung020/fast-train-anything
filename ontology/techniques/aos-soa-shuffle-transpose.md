# Convert AoS (xyz xyz...) to SoA (xxx yyy zzz) with shuffles/unpack, process in SIMD, convert back (`aos-soa-shuffle-transpose`)

- Category: `simd-intrinsics`
- Bottleneck: `instruction-throughput`, `memory-bandwidth`
- Repositories: 1

Also known as: Convert AoS (xyz xyz…) to SoA (xxx yyy zzz) via shuffle/unpack for SIMD processing, then convert back

## Cases

### [intel/optimization-manual](../../analyses/intel__optimization-manual.md)

- Evidence: [chap7/ex3/swizzling_sse.c · swizzling_sse](https://github.com/intel/optimization-manual/blob/8993291d54951e25617a47e8b345451db404cf2c/chap7/ex3/swizzling_sse.c), [chap7/ex6/deswizzling_rgb_sse.c · deswizzling_rgb_sse](https://github.com/intel/optimization-manual/blob/8993291d54951e25617a47e8b345451db404cf2c/chap7/ex6/deswizzling_rgb_sse.c)
- Use in training: Transitional fix converting existing AoS sim state to SoA only at SIMD kernel entry
- Pitfalls: Converting every step lets shuffle cost eat the gain — the real fix is storing as SoA (soa-layout)

