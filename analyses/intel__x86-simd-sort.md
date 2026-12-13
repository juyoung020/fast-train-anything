# intel/x86-simd-sort

## Overview
A NumPy sorting backend. AVX-512 compressstore partitioning + register bitonic network.

## Speed claims
| Claim | Source |
|---|---|
| Up to 3x with OpenMP parallelism | README.md (off by default) |

## Techniques
1. **compressstore partitioning** (`simd-sorting-network`): `src/xss-common-qsort.h`:
```cpp
int amount_ge_pivot = _mm_popcnt_u32((int)k);
vtype::mask_compressstoreu(left_addr, vtype::knot_opmask(k), reg);
vtype::mask_compressstoreu(right_addr + vtype::numlanes - amount_ge_pivot, k, reg);
```
Two-direction compressed stores with a single comparison mask, zero branches. Below 128, `xss-reg-networks.hpp` bitonic. AVX2 emulates compressstore.
2. **Unrolled partitioning** (`multi-accumulator-unroll`): preloads num_unroll vectors from both ends.
3. **CPUID dispatch**: `lib/x86simdsort.cpp`, `XSS_DISABLE_AVX512`.
4. **OpenMP threshold** (`thread-oversubscription-guard`).

## Use in training
Sorting for prioritized replay sampling, top-k, and median/percentile (reward normalization).

## Sources
- https://github.com/intel/x86-simd-sort/blob/a96a61d788a4cfacb50d182052186a8c36da5269/src/xss-common-qsort.h
- https://github.com/intel/x86-simd-sort/blob/a96a61d788a4cfacb50d182052186a8c36da5269/README.md
