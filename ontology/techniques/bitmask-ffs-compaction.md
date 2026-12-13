# Gather comparison results into a bitmask via set.gtu.s32.bf16x2 -> prmt -> dp4a and scan once (`bitmask-ffs-compaction`)

- Category: `simd-intrinsics`
- Bottleneck: `branch-divergence`, `instruction-throughput`
- Repositories: 1

Also known as: Gather comparison results into a bitmask via set.gtu.s32.bf16x2 → prmt → dp4a, scan once, and write only hit elements to shared memory via __ffs(mask)/mask&=mask-1

## Cases

### [deepseek-ai/DeepSelect](../../analyses/deepseek-ai__DeepSelect.md)

- Evidence: [csrc/cuda_kernels/common_parts.cuh · scan_segs (set.gtu.s32.bf16x2, prmt.b32, dp4a.s32.s32, __ffs)](https://github.com/deepseek-ai/DeepSelect/blob/e90f113014a2b8ad49082ecc4829c4511b1e9c13/csrc/cuda_kernels/common_parts.cuh)
- Use in training: In stream compaction (filter) kernels, use one mask pass + bit iteration instead of two scans (count + write).
- Pitfalls: .gtu also hits on NaN — intentionally used for NaN detection.

```
"set.gtu.s32.bf16x2 r0, %1, %3;\n"
"prmt.b32 ind, r0, r1, 0x7531;\n"
"dp4a.s32.s32 nib, ind, 0xF8FCFEFF, 0;\n"
"mad.lo.u32 %0, %0, 16, nib;\n"
...
uint32_t e = __ffs(mask) - 1u; mask &= mask - 1u;
```

