# To hide FMA latency use independent accumulators >= latency x pipe count (Neoverse V2 FMLA 4 cycles, 4 V pipes) (`fma-latency-multi-accumulator`)

- Category: `simd-intrinsics`
- Bottleneck: `instruction-throughput`, `latency-bound`
- Repositories: 1

Also known as: To hide FMA latency, independent accumulators >= latency x pipe count (Neoverse V2 FMLA 4 cycles, 4 V pipes)

## Cases

### [ARM-software/acle](../../analyses/ARM-software__acle.md)

- Evidence: [https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/AArch64/AArch64SchedNeoverseV2.td · V2Wr_VFMA Latency = 4; V2Rd_VFMA SchedReadAdvance<2>; V2UnitV = V0..V3](https://github.com/llvm/llvm-project/blob/main/llvm/lib/Target/AArch64/AArch64SchedNeoverseV2.td), [neon_intrinsics/advsimd.md · vfmaq_f32](https://github.com/ARM-software/acle/blob/6060ef0ad493b55d028ef1ccb8054dbdb6c9e6b6/neon_intrinsics/advsimd.md)
- Use in training: Unroll dot-product/GEMV loops on ARM CPUs to 8+ vfmaq accumulators
- Pitfalls: Estimate: with accumulator forwarding (ReadAdvance 2) the same-accumulator chain latency is 2 -> 8+ independent accumulators to saturate 4 pipes
- Pitfalls: A single-accumulator dot product gets at most 1/8 of peak throughput (estimate)

```
def V2UnitV   : ProcResGroup<[V2UnitV0, V2UnitV1, V2UnitV2, V2UnitV3]>;
def V2Wr_VFMA : SchedWriteRes<[V2UnitV]> { let Latency = 4; }
def V2Rd_VFMA : SchedReadAdvance<2, [V2Wr_VFM, V2Wr_VFMA]>;
```

