# Fuse crop, flip, normalize, channel transpose, and padding into one read-once write-once kernel (`fused-preprocess-kernel`)

- Category: `kernel-fusion`
- Bottleneck: `memory-roundtrip`, `preprocessing-cost`
- Repositories: 1

Also known as: Fuse crop, flip, normalize, channel transpose and padding into a single kernel with one read and one write

## Cases

### [NVIDIA/DALI](../../analyses/NVIDIA__DALI.md)

- Evidence: [dali/kernels/slice/slice_flip_normalize_permute_pad_gpu.h · SliceFlipNormalizePermutePadGpu](https://github.com/NVIDIA/DALI/blob/f0763b404c0dcc223d2e4c23c298ee9b489251f0/dali/kernels/slice/slice_flip_normalize_permute_pad_gpu.h)
- Use in training: Merge pre-training normalization, dtype conversion and HWC->CHW into one op instead of separate ones, cutting 4 memory round-trips to 1

