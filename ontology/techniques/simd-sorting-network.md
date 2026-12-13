# Partition: two mask_compressstoreu calls with compare mask k (`simd-sorting-network`)

- Category: `simd-intrinsics`
- Bottleneck: `branch-divergence`, `instruction-throughput`
- Repositories: 2

Also known as: Partition: two mask_compressstoreu with compare mask k — ~k lanes compress-stored at the left store position, k lanes at the right store position (right + numlanes - popcnt(k)); under 128 elements a register bitonic network / VQSort sorts with in-register sorting networks (sorting_networks-inl.h) + SIMD partitioning

## Cases

### [google/highway](../../analyses/google__highway.md)

- Evidence: [hwy/contrib/sort/sorting_networks-inl.h · sorting network](https://github.com/google/highway/blob/0726824ed51f0703729a438b56a4d58a0337be3c/hwy/contrib/sort/sorting_networks-inl.h), [hwy/contrib/sort/vqsort-inl.h · VQSort](https://github.com/google/highway/blob/0726824ed51f0703729a438b56a4d58a0337be3c/hwy/contrib/sort/vqsort-inl.h)
- Effect: claim: about 10x std::sort; source: hwy/contrib/sort/README.md; conditions: 2022-06-07, large arrays, built-in types
- Use in training: SIMD sort for prioritized replay, top-k and median computations
- Pitfalls: Sorting network fixed cost is high for small arrays

### [intel/x86-simd-sort](../../analyses/intel__x86-simd-sort.md)

- Evidence: [src/xss-common-qsort.h · avx512_double_compressstore / partition_vec](https://github.com/intel/x86-simd-sort/blob/a96a61d788a4cfacb50d182052186a8c36da5269/src/xss-common-qsort.h), [src/xss-reg-networks.hpp · register sorting network](https://github.com/intel/x86-simd-sort/blob/a96a61d788a4cfacb50d182052186a8c36da5269/src/xss-reg-networks.hpp)
- Use in training: Sorting for prioritized replay, top-k and percentiles via branch-free SIMD partitioning
- Pitfalls: AVX2 lacks compressstore, so it is emulated in avx2-emu-funcs.hpp (table-based permute)
- Pitfalls: Min/max vectors updated during partitioning are used for the next recursion pivot and termination

```
int amount_ge_pivot = _mm_popcnt_u32((int)k);
vtype::mask_compressstoreu(left_addr, vtype::knot_opmask(k), reg);
vtype::mask_compressstoreu(right_addr + vtype::numlanes - amount_ge_pivot, k, reg);
return amount_ge_pivot;
```

