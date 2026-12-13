# Same function in accuracy tiers: xsinf_u1 (1.0 ULP, double-float arithmetic) / xsinf (`ulp-accuracy-tiers`)

- Category: `precision`
- Bottleneck: `instruction-throughput`, `numerical-drift`
- Repositories: 2

Also known as: Accuracy classes by directory - cr (correctly rounded), ha (<1 ULP), la (<3.5 ULP), pa (custom trade-off); each function records measured max error via TEST_ULP / Split the same function into xsinf_u1 (1.0 ULP, double-float arithmetic) / xsinf (3.5 ULP) / xfastsinf_u3500 so the caller chooses accuracy versus speed

## Cases

### [ARM-software/optimized-routines](../../analyses/ARM-software__optimized-routines.md)

- Evidence: [math/README.md · cr/ ha/ la/ pa/](https://github.com/ARM-software/optimized-routines/blob/38b7e2becbc24c8818186f66497bbe3578e8162c/math/README.md), [math/aarch64/advsimd/la/expf.c · TEST_ULP (MATH_NAME (advsimd, la, f32, exp), 1.49)](https://github.com/ARM-software/optimized-routines/blob/38b7e2becbc24c8818186f66497bbe3578e8162c/math/aarch64/advsimd/la/expf.c)
- Use in training: Use la for activation functions, ha for accumulated physical quantities - pin error bounds in test comments

```
/* Single-precision vector expf routine.
   The maximum error is 1.44 +0.5 ULP: */
TEST_ULP (MATH_NAME (advsimd, la, f32, exp), 1.49)
TEST_SYM_INTERVAL (MATH_NAME (advsimd, la, f32, exp), 0x1p-23, SpecialBound, 50000)
```

### [shibatch/sleef](../../analyses/shibatch__sleef.md)

- Evidence: [src/libm/sleefsimdsp.c · xsinf / xsinf_u1 / xfastsinf_u3500](https://github.com/shibatch/sleef/blob/7623d6cfa2712462880fa63a4d0f0b5f775d1a83/src/libm/sleefsimdsp.c)
- Use in training: Use the 3.5 ULP version for neural-network activations and observation features, and the 1 ULP version only for accumulating values such as rewards and physics integration
- Pitfalls: The u1 version carries the error in two floats (df), so the operation count is several times larger
- Pitfalls: The fast version recomputes with xsinf when out of range (vsel) - truly fast if the input range is known

```
EXPORT CONST vfloat xsinf(vfloat d) {           // 3.5 ULP
EXPORT CONST vfloat xsinf_u1(vfloat d) {        // 1.0 ULP, dfmul_vf2_* (double-float)
EXPORT CONST vfloat xfastsinf_u3500(vfloat d) { // 3500 ULP
```

