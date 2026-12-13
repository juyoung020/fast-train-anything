# shibatch/sleef

## Overview
A SIMD transcendental-function library (used by PyTorch `Vectorized` math). One source (`src/libm/sleefsimdsp.c`) is generated per ISA through helper macros (`vmla_vf_vf_vf_vf` etc.).

## Speed claims
No numbers in the README (only a link to the TPDS 2019 paper).

## Techniques
1. **Accuracy levels** (`ulp-accuracy-tiers`): `xsinf` (3.5 ULP), `xsinf_u1` (1 ULP, double-float `dfmul_vf2_*`), `xfastsinf_u3500`.
2. **Whole-vector fast-path check** (`uniform-fastpath-vector-check`):
```c
d = vmla_vf_vf_vf_vf(u, vcast_vf_f(-PI_A2f), d);   // Cody-Waite 3-term range reduction
vopmask g = vlt_vo_vf_vf(vabs_vf_vf(r), vcast_vf_f(TRIGRANGEMAX2f));
if (!LIKELY(vtestallones_i_vo32(g))) { ... rempif(r) ... }   // rare large arguments
```
Splitting π into 3~4 floats and subtracting with FMA gives range reduction without extra precision. Large arguments (Payne-Hanek, `Sleef_rempitabsp` gather) are handled only after a whole-vector check.
3. **Polynomial approximation** (`vector-math-library`): a 4-term odd polynomial in Horner form.
4. **Dispatcher generation** (`isa-feature-tiered-kernels`): `mkdisp.c`, `dispavx.c.org`.

## Verification
TLFloat multiprecision reference ULP tester, DFT compared against FFTW.

## Use in training
Only accumulated physical quantities use 1 ULP, the rest 3.5 ULP. For functions where normal inputs dominate, amortize branch cost with an "all lanes normal" check.

## Sources
- https://github.com/shibatch/sleef/blob/7623d6cfa2712462880fa63a4d0f0b5f775d1a83/src/libm/sleefsimdsp.c
- https://github.com/shibatch/sleef/blob/7623d6cfa2712462880fa63a4d0f0b5f775d1a83/README.adoc
