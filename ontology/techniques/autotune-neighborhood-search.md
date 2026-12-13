# Autotune a new size bucket by measuring only candidates that change 1-2 parameters from measured neighbor-bucket winners (`autotune-neighborhood-search`)

- Category: `autotuning`
- Bottleneck: `developer-time`, `gpu-idle`, `straggler`
- Repositories: 1

Also known as: Autotune for a new size bucket measures only candidates changing 1-2 parameters from already-measured neighbor bucket winners

## Cases

### [axolotl-ai-cloud/axolotl](../../analyses/axolotl-ai-cloud__axolotl.md)

- Evidence: [src/axolotl/integrations/kernels/autotune_neighborhood.py · nearest_winner / _distance](https://github.com/axolotl-ai-cloud/axolotl/blob/7ac782c813ce9c17f1e30ed8bf9a4864ebbf1ee7/src/axolotl/integrations/kernels/autotune_neighborhood.py)
- Use in training: Cut runtime tuning cost of kernels whose input sizes keep changing (routing row counts, etc.)
- Pitfalls: NVFP4 variants have over 100 candidates in the full grid; measuring all makes EP peers wait while each rank benchmarks

```
Winners barely move between buckets of the same (N, K) ... once an autotuner holds a winner
for a key that differs only in the bucketed arguments, a new key only benchmarks configs within
distance parameter changes of that winner (distance 1 = vary one of BLOCK_M/BLOCK_N/BLOCK_K/num_warps/num_stages)
BUCKET_KEYS = ("M_BUCKET", "B_BIN", "M")
```

