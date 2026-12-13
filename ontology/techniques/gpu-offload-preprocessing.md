# Move image decode, resize, crop, normalize and augmentation from CPU to GPU operators (mixed-backend decoder) (`gpu-offload-preprocessing`)

- Category: `preprocessing-reduction`
- Bottleneck: `dataloader-stall`, `gpu-idle`, `preprocessing-cost`
- Repositories: 2

Also known as: Mask generation (CPU) overlaps with the GPU forward pass and only the application is a GPU kernel - overlap when integrated into an engine / Move image decoding, resize, crop, normalization and augmentation from CPU to GPU operators (mixed-backend decoder)

## Cases

### [NVIDIA/DALI](../../analyses/NVIDIA__DALI.md)

- Evidence: [dali/operators/imgcodec/mixed_decoder.cc · mixed decoder (host Huffman + GPU IDCT and color conversion)](https://github.com/NVIDIA/DALI/blob/f0763b404c0dcc223d2e4c23c298ee9b489251f0/dali/operators/imgcodec/mixed_decoder.cc), [dali/kernels/imgproc/resample/bilinear_impl.cuh · LinearHorz_Channels](https://github.com/NVIDIA/DALI/blob/f0763b404c0dcc223d2e4c23c298ee9b489251f0/dali/kernels/imgproc/resample/bilinear_impl.cuh), [dali/kernels/slice/slice_flip_normalize_permute_pad_gpu.h · crop, flip, normalize, transpose and pad in one kernel](https://github.com/NVIDIA/DALI/blob/f0763b404c0dcc223d2e4c23c298ee9b489251f0/dali/kernels/slice/slice_flip_normalize_permute_pad_gpu.h)
- Use in training: Fuse observation-image preprocessing (resize, normalize, frame stack) into one GPU kernel instead of the CPU to remove dataloader stalls
- Pitfalls: Passing the channel count as a template constant (static_channels) unrolls the inner loop; a dynamic count uses a generic loop
- Pitfalls: The nvJPEG mixed decoder creates its own threads and always pins them (affine)

```
for (int c = 0; c < channels; c++) {
  float a = __ldg(&in0[c]);
  float b = __ldg(&in1[c]);
  float tmp = __fmaf_rn(b-a, q, a);    // linear interpolation as a single FMA
  out_row[cx + c] = ConvertSat<Dst>(tmp);
}
```

### [mlc-ai/xgrammar](../../analyses/mlc-ai__xgrammar.md)

- Evidence: [python/xgrammar/kernels/apply_token_bitmask_inplace_cuda.py · apply_token_bitmask_inplace_cuda](https://github.com/mlc-ai/xgrammar/blob/e9413e1acf88f24c28e11cc9f31862b8411ae19f/python/xgrammar/kernels/apply_token_bitmask_inplace_cuda.py)
- Use in training: Overlap CPU-side action-mask computation with the next forward pass
- Pitfalls: Inferred - if mask generation takes longer than the forward pass the GPU waits - it must be kept short with the adaptive cache

