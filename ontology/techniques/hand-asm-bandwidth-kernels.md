# Hand-written assembly stream kernels with 4x unroll, zmm registers and non-temporal stores to measure the bandwidth ceiling (`hand-asm-bandwidth-kernels`)

- Category: `simd-intrinsics`
- Bottleneck: `memory-bandwidth`
- Repositories: 1

Also known as: Measured bandwidth ceiling with hand-assembly stream kernels using 4x unrolling, zmm registers and non-temporal (NT) stores

## Cases

### [RRZE-HPC/likwid](../../analyses/RRZE-HPC__likwid.md)

- Evidence: [bench/x86-64/stream_mem_avx512.ptt · LOOP 32 (vmovntpd)](https://github.com/RRZE-HPC/likwid/blob/f63f217d1ddcebfe23fb0586df1495bee69fc940/bench/x86-64/stream_mem_avx512.ptt), [bench/x86-64/stream_avx512_fma.ptt · vfmadd213pd](https://github.com/RRZE-HPC/likwid/blob/f63f217d1ddcebfe23fb0586df1495bee69fc940/bench/x86-64/stream_avx512_fma.ptt), [bench/armv8/add_sve512.ptt · SVE kernel](https://github.com/RRZE-HPC/likwid/blob/f63f217d1ddcebfe23fb0586df1495bee69fc940/bench/armv8/add_sve512.ptt)
- Use in training: For CPU-side large-buffer initialization and copies (replay-buffer writes), remove RFO traffic with NT stores
- Pitfalls: NT stores leave no data in cache, so they hurt for data that will be read again immediately
- Pitfalls: Regular stores cause write-allocate (RFO) so real traffic is 1.33x (triad 24->32 B/iter)

```
LOOP 32
vmovaps    zmm1, [STR1 + GPR1*8]
vmovaps    zmm2, [STR1 + GPR1*8+64]
vfmadd213pd zmm1, zmm5, [STR2 + GPR1*8]
vmovntpd    [STR0 + GPR1*8]   , zmm1     ; cache-bypassing store (removes write-allocate read)
```

