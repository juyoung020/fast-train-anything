# Depthwise conv copies one channel at a time to a temp buffer, writes output over the input (`inplace-depthwise-channel-buffer`)

- Category: `memory-saving`
- Bottleneck: `memory-capacity`
- Repositories: 1

Also known as: Copy a depthwise convolution one channel at a time into a temp buffer and overwrite the output in the input's place

## Cases

### [mit-han-lab/tinyengine](../../analyses/mit-han-lab__tinyengine.md)

- Evidence: [TinyEngine/src/kernels/int_forward_op/patchpadding_depthwise_kernel3x3_stride1_inplace_CHW.c · patchpadding_depthwise_kernel3x3_stride1_inplace_CHW](https://github.com/mit-han-lab/tinyengine/blob/47bb283ce9d7e33c6fea623b3792726046dc9cfa/TinyEngine/src/kernels/int_forward_op/patchpadding_depthwise_kernel3x3_stride1_inplace_CHW.c)
- Use in training: For channel-independent ops (normalization, depthwise, elementwise), do not allocate a separate output buffer - update in place + a temp buffer of one channel
- Pitfalls: Stride 2 changes the overwrite order because the output is smaller - a separate kernel and scheduler flag (stride2_inplace_idx)
- Pitfalls: Not possible for ops with cross-channel dependencies (regular conv)

```
q7_t *inplace_out = input;           // output = input location
for (c = 0; c < input_ch; c++){
    ... // copy channel c from HWC -> CHW into cols_8b (one channel size, padding included)
    patch_depthwise_kernel3x3_stride1_inplace_kernel_CHW(..., inplace_out, ..., cols_8b_start, ...);
    inplace_out++; input++; ksrc += 9;
}
```

