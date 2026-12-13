# Partition domain by analytic boundaries, compress per-region tables with low-rank SVD (r=20) + per-mode cubic Hermite; singular patches use the original model (`region-atlas-lowrank-table`)

- Category: `model-reduction`
- Bottleneck: `cache-miss`, `memory-capacity`, `wallclock-eval-cost`
- Repositories: 1

Also known as: Partition the domain along analytic boundaries, compress each region's table with low-rank SVD (r=20) + per-mode cubic Hermite, fall back to the original model only in singular patches

## Cases

### [CoolProp/CoolProp](../../analyses/CoolProp__CoolProp.md)

- Evidence: [Web/coolprop/SVDSBTL.rst · Region atlas / Per-region SVD / critical patch](https://github.com/CoolProp/CoolProp/blob/fde5289a2d1cdc1eebabc7f2837bcac6adda8f3c/Web/coolprop/SVDSBTL.rst), [dev/bench_svdsbtl_ph.cpp · (bench)](https://github.com/CoolProp/CoolProp/blob/fde5289a2d1cdc1eebabc7f2837bcac6adda8f3c/dev/bench_svdsbtl_ph.cpp)
- Effect: claim: ~300-400 ns/probe, 7-14 MB on disk; source: Web/coolprop/SVDSBTL.rst; conditions: Apple Silicon, batched fast_evaluate, outside critical patch
- Use in training: Compress 2D+ tables (aero coefficients etc.) at low rank to fit GPU shared memory/L2, using the original model only in singular regions
- Pitfalls: The cusp (critical point) cannot be represented at low rank -> only a rectangular patch falls back to the original backend
- Pitfalls: Properties spanning orders of magnitude are log-transformed before SVD
- Pitfalls: Needs a memory cache size cap (SVDSBTL_SURFACE_CACHE_MAX_SIZE_MB=512)

```
represented as a rank-r SVD of a dense N_h x N_p (default 200 x 800, r = 20) sample grid
Density and transport properties use a log transform (rho = exp(sum_k S_k U_k V_k))
```

