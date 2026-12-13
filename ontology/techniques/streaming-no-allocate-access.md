# Single-pass data via ld.global.L1::no_allocate (non-temporal) loads to avoid cache pollution (`streaming-no-allocate-access`)

- Category: `memory-layout`
- Bottleneck: `cache-miss`, `memory-bandwidth`
- Repositories: 1

Also known as: Prevent cache pollution for once-through data with ld.global.L1::no_allocate (non-temporal) loads

## Cases

### [sgl-project/sglang](../../analyses/sgl-project__sglang.md)

- Evidence: [python/sglang/kernels/jit/csrc/kvcacheio/hicache.cuh · load_nc](https://github.com/sgl-project/sglang/blob/01efe0f4da6e3bfeb8fc8506fb03e974dc8e1271/python/sglang/kernels/jit/csrc/kvcacheio/hicache.cuh)
- Use in training: For mass-copy kernels without reuse, such as replay-buffer copies and checkpoint writes, use non-temporal loads and stores to protect compute kernels' caches
- Pitfalls: ROCm has no PTX so it uses __builtin_nontemporal_load, and splitting into several 32-bit loads can lose vectorization and the hint (comment)

```
SGL_DEVICE uint2 load_nc(const uint2* __restrict__ src) {
  uint32_t tmp0, tmp1;
  asm volatile("ld.global.L1::no_allocate.v2.b32 {%0,%1},[%2];" : "=r"(tmp0), "=r"(tmp1) : "l"(src));
```

