# Apply 32-bit packed bitmasks to logits in place: 128-bit groups per thread, skip all-allowed groups, write one -inf group for all-forbidden without reading (`packed-bitmask-logit-mask-kernel`)

- Category: `postprocessing-reduction`
- Bottleneck: `launch-overhead`, `memory-bandwidth`, `postprocessing-cost`
- Repositories: 1

Also known as: Apply a 32-bit packed bitmask to logits in place - 128-bit groups per thread, skip a group if all allowed, and if all forbidden write one -inf group, skipping the read too

## Cases

### [mlc-ai/xgrammar](../../analyses/mlc-ai__xgrammar.md)

- Evidence: [python/xgrammar/kernels/apply_token_bitmask_inplace_cuda.cu · LogitsBitmaskKernel](https://github.com/mlc-ai/xgrammar/blob/e9413e1acf88f24c28e11cc9f31862b8411ae19f/python/xgrammar/kernels/apply_token_bitmask_inplace_cuda.cu)
- Use in training: Send discrete action masking as bit packs instead of a bool tensor to cut H2D volume 32x and apply in place on the GPU
- Pitfalls: The indices argument selects and processes only the batch rows that need a mask (blockIdx.y -> indices)

```
const uint32_t bitmask_val =
    (~bitmask_gmem_ptr[offset / BITS_PER_BLOCK] >> (bitmask_inner_idx * kAlignment)) & kPackedMask;
if (bitmask_val == 0) { continue; }
if (bitmask_val == kPackedMask) {
  *reinterpret_cast<PackedT*>(logits_gmem_ptr + offset) = PackedNegativeInfinity<T, PackedT>();
  continue;
}
```

