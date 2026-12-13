# Dispatch copy path by size: memcpy (small) / rep movsb (ERMS) / non-temporal stores (large) (`size-threshold-memcpy-dispatch`)

- Category: `simd-intrinsics`
- Bottleneck: `cache-miss`, `memory-bandwidth`
- Repositories: 1

Also known as: Dispatch that picks the memcpy (small) / rep movsb (ERMS) / non-temporal store (large transfers) path by copy size

## Cases

### [openucx/ucx](../../analyses/openucx__ucx.md)

- Evidence: [src/ucs/arch/x86_64/cpu.c · ucs_x86_nt_buffer_transfer](https://github.com/openucx/ucx/blob/b8816ba31116e947681a2259fb3398b00e59d4a9/src/ucs/arch/x86_64/cpu.c), [src/ucs/arch/x86_64/cpu_nt_avx2.inl · ucs_x86_avx2_nt_tail_copy](https://github.com/openucx/ucx/blob/b8816ba31116e947681a2259fb3398b00e59d4a9/src/ucs/arch/x86_64/cpu_nt_avx2.inl)
- Use in training: When passing large observation and replay buffers from CPU to shared memory, use NT stores for destinations that will not be read again and memcpy for small ones
- Pitfalls: No NT prefetch on the source side - NT-prefetching a Modified line causes a write-back, doubling write pressure (comment)
- Pitfalls: Below 3072B, memcpy is used because vector and NT setup cost more
- Pitfalls: The threshold differs by CPU vendor table (ucs_cpu_builtin_memcpy)

```
const size_t min_nt_buffer_transfer_size = 3072;
if (ucs_likely(len < min_nt_buffer_transfer_size)) { memcpy(dst, src, len); return; }
/* force nontemporal stores for large transfers */
if (ucs_unlikely(total_len > ucs_global_opts.arch.nt_dest_threshold)) hint = UCS_ARCH_MEMCPY_NT_DEST;
if (hint & UCS_ARCH_MEMCPY_NT_DEST) { ucs_x86_nt_dst_buffer_transfer(dst, src, len); return; }
if (len > ucs_global_opts.arch.builtin_memcpy_min) { ucs_x86_memcpy_erms(dst, src, len); return; }
```

