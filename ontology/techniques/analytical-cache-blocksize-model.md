# Compute SVE block sizes analytically from cache associativity (W), set count (N), line size (C): kc = floor((W_L1-1)/(1+nr/mr))·N_L1·C_L1 (`analytical-cache-blocksize-model`)

- Category: `cache-blocking`
- Bottleneck: `cache-miss`
- Repositories: 1

Also known as: Compute SVE block sizes analytically from cache associativity (W), set count (N) and line size (C): kc = floor((W_L1-1)/(1+nr/mr))·N_L1·C_L1, mc from the ways remaining in L2

## Cases

### [flame/blis](../../analyses/flame__blis.md)

- Evidence: [kernels/armsve/3/bli_armsve_utils.c · BLIS_SVE_W_L1 / k_c / m_c computation](https://github.com/flame/blis/blob/190611518155446aea76e7306c98c999a1a5cfdd/kernels/armsve/3/bli_armsve_utils.c)
- Use in training: Initial block sizes on a new Arm server from cache geometry alone, without autotuning
- Pitfalls: Cache geometry can be overridden by env vars (BLIS_SVE_W_L1 etc.) but wrong values crater performance

```
dim_t k_c = (dim_t)( floor((W_L1 - 1.0)/(1.0 + (double)n_r/m_r)) * N_L1 * C_L1 ) ...
dim_t C_Ac = W_L2 - 1 - ceil( (2.0 * k_c * n_r * S_Data)/(C_L2 * N_L2) );
dim_t m_c = C_Ac * (N_L2 * C_L2)/(k_c * S_Data);
```

