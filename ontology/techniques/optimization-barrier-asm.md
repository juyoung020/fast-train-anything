# Bind values as input/inout operands of empty inline asm to block compiler dead-code elimination and constant propagation (`optimization-barrier-asm`)

- Category: `measurement`
- Bottleneck: `measurement-error`
- Repositories: 2

Also known as: Bind values as input/in-out operands of empty inline asm to block compiler result elimination and constant propagation / Prevent result elimination with std::hint::black_box

## Cases

### [bheisler/criterion.rs](../../analyses/bheisler__criterion.rs.md)

- Evidence: [src/bencher.rs · black_box(routine())](https://github.com/bheisler/criterion.rs/blob/3dbc6c618acb48885066422d81d50729aa17b2b7/src/bencher.rs)
- Use in training: Wrap results in black_box in Rust kernel benches

### [google/benchmark](../../analyses/google__benchmark.md)

- Evidence: [include/benchmark/utils.h · DoNotOptimize, ClobberMemory](https://github.com/google/benchmark/blob/7440d55e581abea0a69bc29967df8b0dd9a66b97/include/benchmark/utils.h)
- Use in training: In SIMD reward/observation function benches, discarded results vanish entirely, so always add barriers
- Pitfalls: "memory" clobber forces all memory reloads and can slow the measured code itself
- Pitfalls: const-reference variant deprecated (cannot pin value in a register)
- Pitfalls: Verify generated assembly is as intended via FileCheck-based assembly tests (docs/AssemblyTests.md)

```
inline BENCHMARK_ALWAYS_INLINE void DoNotOptimize(Tp& value) {
#if defined(__clang__)
  asm volatile("" : "+r,m"(value) : : "memory");
#else
  asm volatile("" : "+m,r"(value) : : "memory");
#endif }
```

