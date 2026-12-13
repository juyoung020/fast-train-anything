# SVDQuant: absorb outliers into 16-bit low-rank branches L1·L2, quantize only the residual to 4 bits (`low-rank-outlier-branch-fused`)

- Category: `kernel-fusion`
- Bottleneck: `memory-roundtrip`, `numerical-drift`
- Repositories: 1

Also known as: SVDQuant - absorb outliers into 16-bit low-rank branches L1 and L2 and quantize only the residual to 4 bits, fusing the low-rank down into the activation-quantization kernel and the up into the 4-bit GEMM epilogue to remove extra memory round trips

## Cases

### [nunchux-ai/nunchaku](../../analyses/nunchux-ai__nunchaku.md)

- Evidence: [src/kernels/zgemm/gemm_w4a4.cuh · quantize_w4a4_fuse_lora_kernel](https://github.com/nunchux-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/src/kernels/zgemm/gemm_w4a4.cuh), [src/kernels/zgemm/lora.cuh · Lora::EpilogueLoraDown](https://github.com/nunchux-ai/nunchaku/blob/302e0e97024ebd68688fe890e5df83731edf7b54/src/kernels/zgemm/lora.cuh)
- Effect: claim: Low-rank-branch overhead 57% -> removed by fusion; source: README.md; conditions: rank 32
- Use in training: When a main path + a small auxiliary path (LoRA adapter, residual correction) share the same input/output, merge the kernels to remove extra reads and writes (also applies to QLoRA training)
- Pitfalls: The principle is to merge the two kernels that use the same input (down projection, quantization) and the two that write the same output (up projection, 4-bit GEMM)
- Pitfalls: Fusing GLU halves N (fuse_glu) - mind the index convention

```
template<bool fuse_glu, bool use_fp4>
struct quantize_w4a4_fuse_lora_kernel {
    ... Base::template load_act_to_fpsum<fuse_glu>()(args.input + m_offset * args.actualN + n_offset, ...
    EpilogueLoraDown()(binfo, ..., {.lora_wgt_down = args.lora_wgt_down, .lora_act = args.lora_act, .rank = args.lora_rank});
    EpilogueQuantize<false, false, use_fp4>()(..., {.qout = args.output, ..., .smooth_factor = args.smooth_factor});
```

