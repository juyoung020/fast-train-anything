# Unroll the partition loop by num_unroll vectors (preload num_unroll vectors from both ends to free space) (`multi-accumulator-unroll`)

- Category: `simd-intrinsics`
- Bottleneck: `instruction-throughput`, `latency-bound`
- Repositories: 2

Also known as: Unroll 4x with 4 independent accumulators to hide FMA latency (2 ports x latency 4) / Unroll the partition loop by num_unroll vectors (preload num_unroll vectors from both ends to free store space)

## Cases

### [google/highway](../../analyses/google__highway.md)

- Evidence: [hwy/contrib/dot/dot-inl.h · Dot::Compute](https://github.com/google/highway/blob/0726824ed51f0703729a438b56a4d58a0337be3c/hwy/contrib/dot/dot-inl.h)
- Use in training: Remove latency stalls in dot/sum reductions for reward/observation normalization with 4-accumulator unrolling
- Pitfalls: Unaligned pointers occupy both L1 load ports for a cycle; 8 accumulators bring no gain
- Pitfalls: SVE/RVV vector types are sizeless so vector arrays are impossible → unroll with named variables
- Pitfalls: Accumulation order changes, so results differ bitwise from scalar

```
// Compiler doesn't make independent sum* accumulators, so unroll manually.
// 2 FMA ports * 4 cycle latency = up to 8 in-flight, but that is excessive
// for unaligned inputs (each unaligned pointer halves the throughput
// because it occupies both L1 load ports for a cycle). We cannot have
// arrays of vectors on RVV/SVE, so always unroll 4x.
sum0 = MulAdd(a0, b0, sum0); ... sum3 = MulAdd(a3, b3, sum3);
```

### [intel/x86-simd-sort](../../analyses/intel__x86-simd-sort.md)

- Evidence: [src/xss-common-qsort.h · partition_unrolled (num_unroll, vec_left/vec_right)](https://github.com/intel/x86-simd-sort/blob/a96a61d788a4cfacb50d182052186a8c36da5269/src/xss-common-qsort.h)
- Use in training: Process several independent vectors at once in in-memory in-place partitioning
- Pitfalls: If right - left < 3*num_unroll*numlanes, use the non-unrolled version

