# exp(x)=2^n(1+poly(r)), reduce r with two-term ln2 hi/lo, build scale by shift-adding integer n into exponent bits (`vector-math-library`)

- Category: `simd-intrinsics`
- Bottleneck: `instruction-throughput`
- Repositories: 4

Also known as: Compute sin/exp/log at full vector width with a polynomial approximation (FMA Horner) + bit-manipulation exponent reconstruction / Transcendental functions via SLEEF vector versions (AVX2 4-wide / SSE4 2-wide) / Vector transcendental functions such as sin/cos/exp/log on batch and Payne-Hanek range reduction (rem_pio2) / exp(x)=2^n(1+poly(r)), reduce r with two-term ln2 hi/lo, build the scale by shift-adding integer n into the exponent bits

## Cases

### [ARM-software/optimized-routines](../../analyses/ARM-software__optimized-routines.md)

- Evidence: [math/aarch64/advsimd/la/expf.c · vshlq_n_u32 (..., 23) / exponent_bias](https://github.com/ARM-software/optimized-routines/blob/38b7e2becbc24c8818186f66497bbe3578e8162c/math/aarch64/advsimd/la/expf.c)
- Use in training: Vectorized exp for softmax and GAE discount computation

```
uint32x4_t e = vshlq_n_u32 (vreinterpretq_u32_s32 (vcvtq_s32_f32 (n)), 23);
float32x4_t scale = vreinterpretq_f32_u32 (vaddq_u32 (e, d->exponent_bias));
```

### [PsuAeroacoustics/OpenCOPTER](../../analyses/PsuAeroacoustics__OpenCOPTER.md)

- Evidence: [source/opencopter/math/trigonometry.d · acos (Sleef_finz_acosd4_u10avx2 / Sleef_cinz_acosd2_u10sse4, static if(use_sleef))](https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/source/opencopter/math/trigonometry.d), [source/opencopter/math/sleef.d · SLEEF bindings](https://github.com/PsuAeroacoustics/OpenCOPTER/blob/063a14246b3e583795266ac7efb0932ced62b53e/source/opencopter/math/sleef.d)
- Use in training: If sin/cos/acos in a loop block vectorization, replace them with a vector math library such as SLEEF.
- Pitfalls: Uses the 1.0 ULP (u10) accuracy version - the faster u35 loses accuracy

### [shibatch/sleef](../../analyses/shibatch__sleef.md)

- Evidence: [src/libm/sleefsimdsp.c · xsinf polynomial (2.6083e-06, -1.981e-04, 8.333e-03, -0.16667)](https://github.com/shibatch/sleef/blob/7623d6cfa2712462880fa63a4d0f0b5f775d1a83/src/libm/sleefsimdsp.c)
- Use in training: Use the SLEEF vector versions for CPU-sim trigonometric and exponential functions instead of scalar libm

```
u = vcast_vf_f(2.6083159809786593541503e-06f);
u = vmla_vf_vf_vf_vf(u, s, vcast_vf_f(-0.0001981069071916863322258f));
u = vmla_vf_vf_vf_vf(u, s, vcast_vf_f(0.00833307858556509017944336f));
u = vmla_vf_vf_vf_vf(u, s, vcast_vf_f(-0.166666597127914428710938f));
```

### [xtensor-stack/xsimd](../../analyses/xtensor-stack__xsimd.md)

- Evidence: [include/xsimd/arch/common/xsimd_common_math.hpp · common math functions](https://github.com/xtensor-stack/xsimd/blob/4ed4186e6a402ae5908918a4ad29415be7866664/include/xsimd/arch/common/xsimd_common_math.hpp), [include/xsimd/math/xsimd_rem_pio2.hpp · rem_pio2](https://github.com/xtensor-stack/xsimd/blob/4ed4186e6a402ae5908918a4ad29415be7866664/include/xsimd/math/xsimd_rem_pio2.hpp)
- Use in training: Vectorize trigonometric functions (angle features) in observation computation
- Pitfalls: ULP differences versus libm - use the same implementation when comparing determinism

