# memcpy: 0..32 and 33..128 bytes use fixed overlapping front/back loads and stores to minimize branches (`masked-tail-handling`)

- Category: `simd-intrinsics`
- Bottleneck: `branch-divergence`, `instruction-throughput`, `memory-bandwidth`
- Repositories: 4

Also known as: Branch-free partial ops via AVX-512 opmask (k registers) merge/zero masking / Handle the remaining tail with a FirstN mask or 'overlapping load so the last element lands in the top lane', removing scalar tail loops / Take the tail (mr<16) from an aligned mask table with maskload/maskstore - removing the scalar tail loop / memcpy - 0..32 and 33..128 bytes use fixed loads/stores overlapping from front and back to minimize branches; large copies align to 16B then loop 64B; the tail copies an overlapping 64B from the end

## Cases

### [ARM-software/optimized-routines](../../analyses/ARM-software__optimized-routines.md)

- Evidence: [string/aarch64/memcpy-advsimd.S · Small copies: 0..32 bytes / Write the last iteration and copy 64 bytes from the end](https://github.com/ARM-software/optimized-routines/blob/38b7e2becbc24c8818186f66497bbe3578e8162c/string/aarch64/memcpy-advsimd.S)
- Use in training: Handle tails with overlapping writes in variable-length buffer copies and padding removal

```
/* Small copies: 0..32 bytes.  */
/* Copy 0..3 bytes using a branchless sequence.  */
/* Copy 16 bytes and then align src to 16-byte alignment.  */
/* Write the last iteration and copy 64 bytes from the end.  */
```

### [google/highway](../../analyses/google__highway.md)

- Evidence: [hwy/contrib/dot/dot-inl.h · Dot::Compute (kPaddedToVector / FirstN / i += remaining - N)](https://github.com/google/highway/blob/0726824ed51f0703729a438b56a4d58a0337be3c/hwy/contrib/dot/dot-inl.h)
- Use in training: When entity count is not a multiple of vector width, pad buffers to remove tail branches and finish with one mask
- Pitfalls: Overlapping loads only work when count ≥ N; already-counted lanes must be masked to 0
- Pitfalls: kAssumptions template flags (kMultipleOfVector, kPaddedToVector) delete tail code entirely when the caller guarantees padding

```
if (kIsPaddedToVector) {
  const auto mask = FirstN(d, remaining);
  sum1 = MulAdd(IfThenElseZero(mask, a), IfThenElseZero(mask, b), sum1);
} else {
  // Unaligned load such that the last element is in the highest lane
  i += remaining - N;
  const auto skip = FirstN(d, N - remaining);
```

### [intel/optimization-manual](../../analyses/intel__optimization-manual.md)

- Evidence: [chap18/ex5/mul_zeromask_avx512.s · vmulps zmm0{k1}{z}](https://github.com/intel/optimization-manual/blob/8993291d54951e25617a47e8b345451db404cf2c/chap18/ex5/mul_zeromask_avx512.s), [chap18/ex5/mul_mask_avx512.s · merge mask](https://github.com/intel/optimization-manual/blob/8993291d54951e25617a47e8b345451db404cf2c/chap18/ex5/mul_mask_avx512.s)
- Use in training: SIMD steps that skip finished envs/boundary cells via masks
- Pitfalls: Merge masking ({k1}) depends on the destination register prior value (false dependency) — zero masking ({z}) breaks the dependency chain (why the example compares all three)

```
mov r8, 0x5555
kmovw k1, r8d
vmulps zmm0{k1}{z}, zmm9, zmm8
```

### [salykova/matmul.c](../../analyses/salykova__matmul.c.md)

- Evidence: [src/kernel.c · build_masks / maskload_accum_00](https://github.com/salykova/matmul.c/blob/bde9cb75edb1f74d9ee297abfeae605c0b9416fa/src/kernel.c)
- Use in training: When the entity count is not a multiple of the vector width, handle the last bundle with a mask

```
static int8_t mask[32] __attribute__((aligned(64))) = {-1,...,-1, 0,...,0};
*packed_mask_0 = _mm256_cvtepi8_epi32(_mm_loadu_si64(&mask[16 - mr]));
*C_accum_00 = _mm256_maskload_ps(C, packed_mask_0);
```

