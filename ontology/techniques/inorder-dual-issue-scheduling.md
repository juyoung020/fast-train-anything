# Interleave 64-bit split loads and FMLA for in-order cores (Cortex-A53/A55) (`inorder-dual-issue-scheduling`)

- Category: `simd-intrinsics`
- Bottleneck: `instruction-throughput`, `latency-bound`
- Repositories: 1

Also known as: 64-bit split loads and interleaved FMLA placement for in-order cores (Cortex-A53/A55)

## Cases

### [Tencent/ncnn](../../analyses/Tencent__ncnn.md)

- Evidence: [docs/developer-guide/arm-a53-a55-dual-issue.md · A53 practical guide](https://github.com/Tencent/ncnn/blob/e5cf8b5fc6eef88c1bd91959ca2d17f5fcc3bc8c/docs/developer-guide/arm-a53-a55-dual-issue.md)
- Use in training: When using hand-assembly kernels on low-cost boards (mixed Raspberry Pi A53/A76), separate schedules per core
- Pitfalls: On A53 a 128-bit vector load cannot dual-issue with fmla (2-cycle wait), and no load on the 4th fmla cycle
- Pitfalls: A55 does not need the nop trick - schedules differ per core

```
ldr     d0, [r0]        // low 64 bits of v0, 1 cycle
fmla
ldr     x23, [r0, #8]   // high 64 bits into an integer register, dual-issued with fmla
fmla
add     r0, r0, #16     // pointer update also dual-issued
fmla
ins     v0.d[1], x23    // dual-issued with the next load
```

