# Empty inline asm constraints ("+x", "+w,m") pin accumulators and lhs packets in registers to prevent needless GCC/clang spills (`inline-asm-register-pin`)

- Category: `registers-occupancy`
- Bottleneck: `register-pressure`
- Repositories: 1

Also known as: Pin accumulators and lhs packets in registers with empty inline asm constraints ("+x", "+w,m") to prevent needless GCC/clang spills

## Cases

### [libeigen/eigen](../../analyses/libeigen__eigen.md)

- Evidence: [Eigen/src/Core/products/GeneralBlockPanelKernel.h · gebp_sse_spilling_workaround / gebp_avx_clang_spilling_workaround / gebp_neon_3p_workaround](https://github.com/libeigen/eigen/blob/4ac692e5408be98af64a5944f2ef45ad60d421f3/Eigen/src/Core/products/GeneralBlockPanelKernel.h)
- Use in training: If objdump of an intrinsics kernel shows stack load/store, pin values with empty asm
- Pitfalls: Whether needed differs by compiler and version (EIGEN_GNUC_STRICT_AT_LEAST condition) — inspect the generated assembly
- Pitfalls: Constraints too strict fail to compile when registers run out -> allow a memory alternative (",m")

```
// GCC SSE: prevent register spilling for LHS packets and accumulators.
__asm__("" : "+x"(ACC[0]), "+x"(ACC[1]), "+x"(ACC[2]), "+x"(ACC[3]),
             "+x"(ACC[4]), "+x"(ACC[5]), "+x"(ACC[6]), "+x"(ACC[7]));
__asm__("" : "+w,m"(A[0]), "+w,m"(A[1]), "+w,m"(A[2]));   // NEON 3p
```

