# google/highway

## Overview
A portable SIMD C++ library made by Google (used by Chromium, Firefox, JPEG XL and gemma.cpp). The same source is compiled several times for each target ISA and chosen at run time. The dot, matvec, math and sort in `hwy/contrib` keep register- and port-level judgments in comments, which makes them good teaching material.

## Speed claims
| Claim | Source | Condition |
|---|---|---|
| Often 5–10x | README.md | Versus scalar, conditions unknown |
| About 10x std::sort | hwy/contrib/sort/README.md | 2022-06, large arrays |

## Techniques
### 1. Multi-compilation per target + run-time dispatch (`isa-feature-tiered-kernels`)
- Location: `hwy/foreach_target.h`, `g3doc/impl_details.md`. A "per-target include guard" at the top of the file re-includes the same header per target.
- Pitfall: if SIMD instructions are generated in code outside the target-attribute region, SIGILL.

### 2. 4-accumulator unrolling (`multi-accumulator-unroll`)
`hwy/contrib/dot/dot-inl.h` `Dot::Compute`:
```cpp
// 2 FMA ports * 4 cycle latency = up to 8 in-flight, but that is excessive
// for unaligned inputs (each unaligned pointer halves the throughput ...)
sum0 = MulAdd(a0, b0, sum0); sum1 = MulAdd(a1, b1, sum1); ...
```
- Number of ports × latency = number of FMAs in flight. Unaligned loads use 2 load ports, so it stops at 4.
- Training: directly applicable to reward and observation normalization reductions.

### 3. Masked/overlapping-read tail (`masked-tail-handling`)
`FirstN(d, remaining)` mask, or `i += remaining - N` pulls the last vector back to read overlapping and masks the leading part. With an `kPaddedToVector` assumption flag, if the caller guarantees padding, the tail code disappears at compile time.

### 4. Estrin polynomial (`estrin-polynomial`): `hwy/contrib/math/math-inl.h`
### 5. Cache control (`software-prefetch-distance`, `cache-hint-loads`): `hwy/cache_control.h`
For matvec, the measured result "prefetching the next 1..3 rows gives no gain" is recorded and prefetch is omitted. Sequential access is left to the hardware prefetcher.
### 6. VQSort (`simd-sorting-network`): in-register sorting network + vector partitioning.
### 7. Length-agnostic API (`portable-simd-wrapper`): `Lanes(d)` is a run-time value (SVE/RVV).

## Verification and measurement
- `hwy/tests/*`: repeated tests over all targets × all types. `g3doc/release_testing_process.md`.
- sort README: states hardware, compiler and OS, and warns of kernel-time noise in short runs.

## Anti-patterns
- SIMD outside the target → SIGILL. Increasing the number of accumulators blindly gives no gain with unaligned loads.

## Sources
- https://github.com/google/highway/blob/0726824ed51f0703729a438b56a4d58a0337be3c/hwy/contrib/dot/dot-inl.h
- https://github.com/google/highway/blob/0726824ed51f0703729a438b56a4d58a0337be3c/hwy/contrib/matvec/matvec-inl.h
- https://github.com/google/highway/blob/0726824ed51f0703729a438b56a4d58a0337be3c/hwy/cache_control.h
- https://github.com/google/highway/blob/0726824ed51f0703729a438b56a4d58a0337be3c/hwy/contrib/math/math-inl.h
- https://github.com/google/highway/blob/0726824ed51f0703729a438b56a4d58a0337be3c/hwy/contrib/sort/README.md
