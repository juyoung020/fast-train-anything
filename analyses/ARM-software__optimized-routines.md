# ARM-software/optimized-routines

## Overview
Arm-optimized math and string routines that go into glibc, bionic and LLVM libc.

## Techniques
### Accuracy tiers + ULP test comments (`ulp-accuracy-tiers`)
`cr/ ha/ la/ pa/` directory. `math/aarch64/advsimd/la/expf.c`: `TEST_ULP(..., 1.49)`, per-interval `TEST_SYM_INTERVAL`.

### Constant lane packing (`lane-indexed-constant-packing`)
```c
float32x4_t ln2_c02 = vld1q_f32 (&d->ln2_hi);          // ln2_hi, ln2_lo, c0, c2
float32x4_t r = vfmsq_laneq_f32 (x, n, ln2_c02, 0);
r = vfmsq_laneq_f32 (r, n, ln2_c02, 1);
float32x4_t p = vfmaq_laneq_f32 (d->c1, r, ln2_c02, 2);
```
Four constants in one register. `ptr_barrier(&data)` keeps the compiler from materializing the constants separately.

### Fast-path check (`uniform-fastpath-vector-check`)
`if (unlikely (v_any_u32 (cmp))) return expf_special(...)`: the special path is NOINLINE.

### memcpy overlapping writes (`masked-tail-handling`): `string/aarch64/memcpy-advsimd.S`.
### Exponent bit manipulation exp (`vector-math-library`).

## Sources
- https://github.com/ARM-software/optimized-routines/blob/38b7e2becbc24c8818186f66497bbe3578e8162c/math/aarch64/advsimd/la/expf.c
- https://github.com/ARM-software/optimized-routines/blob/38b7e2becbc24c8818186f66497bbe3578e8162c/math/README.md
- https://github.com/ARM-software/optimized-routines/blob/38b7e2becbc24c8818186f66497bbe3578e8162c/string/aarch64/memcpy-advsimd.S
