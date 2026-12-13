# Range reduction via 3-term Cody-Waite first, then (`uniform-fastpath-vector-check`)

- Category: `divergence`
- Bottleneck: `branch-divergence`, `instruction-throughput`, `register-pressure`
- Repositories: 2

Also known as: Do range reduction first with three-term Cody-Waite, check once with vtestallones whether the whole vector is in the small range, and run the large-argument path (Payne-Hanek rempif) only when rare / Use vcageq to check whether any lane has |x| over the bound (v_any_u32); move special cases into a separate NOINLINE function to protect hot-path registers and code size

## Cases

### [ARM-software/optimized-routines](../../analyses/ARM-software__optimized-routines.md)

- Evidence: [math/aarch64/advsimd/la/expf.c · vcageq_f32 / v_any_u32 / expf_special](https://github.com/ARM-software/optimized-routines/blob/38b7e2becbc24c8818186f66497bbe3578e8162c/math/aarch64/advsimd/la/expf.c)
- Use in training: For functions with mostly normal inputs, one 'any special?' check + separate slow path
- Pitfalls: Comment: the bound is set earlier than actual overflow so some normal inputs take the special path (cost of simplifying to one absolute compare)

```
uint32x4_t cmp = vcageq_f32 (x, d->special_bound);
if (unlikely (v_any_u32 (cmp)))
  return expf_special (poly, n, e, cmp, scale, &d->special_data);
return vfmaq_f32 (scale, poly, scale);
```

### [shibatch/sleef](../../analyses/shibatch__sleef.md)

- Evidence: [src/libm/sleefsimdsp.c · xsinf (vtestallones_i_vo32 / rempif)](https://github.com/shibatch/sleef/blob/7623d6cfa2712462880fa63a4d0f0b5f775d1a83/src/libm/sleefsimdsp.c)
- Use in training: For functions whose inputs are mostly normal (angle normalization, etc.), one 'all lanes normal' check divides the branch cost by the lane count
- Pitfalls: If even one lane has a large value the whole vector pays the slow-path cost (merged with a mask)

```
d = vmla_vf_vf_vf_vf(u, vcast_vf_f(-PI_A2f), d);
d = vmla_vf_vf_vf_vf(u, vcast_vf_f(-PI_B2f), d);
d = vmla_vf_vf_vf_vf(u, vcast_vf_f(-PI_C2f), d);
vopmask g = vlt_vo_vf_vf(vabs_vf_vf(r), vcast_vf_f(TRIGRANGEMAX2f));
if (!LIKELY(vtestallones_i_vo32(g))) { ... rempif(r) ... }
```

