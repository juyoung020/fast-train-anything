# Pack 4 scalar constants (ln2_hi, ln2_lo, c0 (`lane-indexed-constant-packing`)

- Category: `registers-occupancy`
- Bottleneck: `instruction-throughput`, `register-pressure`
- Repositories: 1

Also known as: Place 4 scalar constants (ln2_hi, ln2_lo, c0, c2) side by side in a struct, load into one register with a single vld1q, and use lane-indexed FMA (vfmsq_laneq/vfmaq_laneq) - 4 constant registers become 1

## Cases

### [ARM-software/optimized-routines](../../analyses/ARM-software__optimized-routines.md)

- Evidence: [math/aarch64/advsimd/la/expf.c · ln2_c02 / vfmsq_laneq_f32](https://github.com/ARM-software/optimized-routines/blob/38b7e2becbc24c8818186f66497bbe3578e8162c/math/aarch64/advsimd/la/expf.c)
- Use in training: When constant vectors eat registers in NEON kernels, group them with lane-indexed FMA
- Pitfalls: x86 has no lane-indexed FMA
- Pitfalls: so it cannot be ported as-is (needs broadcast)

```
float32x4_t ln2_c02 = vld1q_f32 (&d->ln2_hi);
float32x4_t n = vrndaq_f32 (vmulq_f32 (x, d->inv_ln2));
float32x4_t r = vfmsq_laneq_f32 (x, n, ln2_c02, 0);
r = vfmsq_laneq_f32 (r, n, ln2_c02, 1);
float32x4_t p = vfmaq_laneq_f32 (d->c1, r, ln2_c02, 2);
float32x4_t q = vfmaq_laneq_f32 (d->c3, r, ln2_c02, 3);
```

